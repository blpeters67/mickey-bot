"""
Voice memos — `/record` yourself, then play it back (or backwards) in voice.

    /record      → the bot joins your voice channel and records *you* (nobody
                   else), with a 🔴 embed and a **Stop** button
    Stop         → the take is encoded to a small mp3 and attached right there,
                   with **Play** and **Play reversed** buttons

Capture rides on the Recording cog's receiver (cogs/recording.py): it already
decrypts every frame (DAVE) and fans it out to subscribers on the receive
thread, so a take is just "keep this one user's frames from now until Stop".
Nothing extra is listened to, and nothing is written to disk until Stop.

Playback goes through the TTS cog's speech queue (cogs/tts.py `play_pcm`), so
it never fights the music: over a playing track the music ducks under the
recording and swells back after, paused music stays where it was, and with
nothing playing it plays on its own. `ttsstop` cuts it off.

The Play buttons are persistent (`DynamicItem`) and carry no state — they read
the audio back from the message's own attachment — so they keep working after
a restart, on any recording ever posted.
"""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import tempfile
import threading
import time
import wave
from dataclasses import dataclass, field

import discord
from discord.ext import commands

from core.config import settings
from core.formatters import fmt_duration
from core.logging_setup import get_logger

from cogs.recording import (
    CHANNELS, FRAME_BYTES, FRAME_SECONDS, SAMPLE_RATE, SAMPLE_WIDTH, SILENCE_FRAME,
)

log = get_logger("voicememo")

try:
    from discord.ext import voice_recv
except Exception:  # pragma: no cover — required by cogs.recording anyway
    voice_recv = None

#: Longest take. Auto-stops here. 5 min of mono mp3 is ~4 MB, which fits a
#: Discord attachment on any server; playback holds ~55 MB of PCM while it plays.
RECORD_MAX_SECONDS = max(5, int(os.getenv("RECORD_MAX_SECONDS", "300")))
#: Most frames one take will keep (the timer stops it, this is the hard cap).
_MAX_FRAMES = int(RECORD_MAX_SECONDS / FRAME_SECONDS) + 50

_COLOR_LIVE = discord.Color.red()
_COLOR_BUSY = discord.Color.orange()
_COLOR_DONE = discord.Color.green()
_COLOR_FAIL = discord.Color.dark_grey()

#: custom_id of the persistent playback buttons.
_PLAY_ID = "rec:play"
_REVERSE_ID = "rec:rev"


# ── pure helpers (unit-tested) ───────────────────────────────────────────────

def frames_to_pcm(frames: list[tuple[float, bytes]], decode) -> bytes:
    """Lay one speaker's Opus frames on a real-time timeline → 48 kHz stereo
    s16le PCM. Starts at their first word and ends at their last (dead air
    before and after is trimmed); pauses *between* words are kept as silence,
    so the take sounds like it did. `decode(opus) -> pcm` is the Opus decoder.
    """
    if not frames:
        return b""
    pcm = bytearray()
    cursor = frames[0][0]
    for arrival, opus in frames:
        gap = arrival - cursor
        if gap >= FRAME_SECONDS:
            pcm += SILENCE_FRAME * int(gap / FRAME_SECONDS)
        try:
            pcm += decode(opus)
        except Exception:
            pcm += SILENCE_FRAME
        cursor = max(cursor, arrival) + FRAME_SECONDS
    return bytes(pcm)


def pcm_seconds(pcm: bytes) -> float:
    return len(pcm) / FRAME_BYTES * FRAME_SECONDS


def playback_cmd(src: str, reverse: bool) -> list[str]:
    """ffmpeg command: any audio file/URL → raw PCM in the mixer's format."""
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", src,
           "-t", str(RECORD_MAX_SECONDS + 5), "-vn"]
    if reverse:
        cmd += ["-af", "areverse"]
    cmd += ["-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", str(CHANNELS), "pipe:1"]
    return cmd


def audio_url(message: discord.Message | None) -> str | None:
    """Where a posted recording's audio lives: its attachment, or — when it
    was too big to attach — the link in its embed."""
    if message is None:
        return None
    for att in message.attachments:
        ctype = (att.content_type or "").lower()
        if ctype.startswith("audio") or att.filename.lower().endswith((".mp3", ".ogg", ".wav")):
            return att.url
    for emb in message.embeds:
        if emb.url:
            return emb.url
    return None


# ── one take in progress ─────────────────────────────────────────────────────

@dataclass(eq=False)
class _Take:
    guild_id: int
    user_id: int
    user_name: str
    voice_channel_id: int
    text_channel: discord.abc.Messageable
    started: float = field(default_factory=time.monotonic)
    frames: list = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    message: discord.Message | None = None
    timer: asyncio.Task | None = None
    finishing: bool = False

    def add(self, arrival: float, opus: bytes) -> None:
        # Receive thread.
        with self.lock:
            if not self.finishing and len(self.frames) < _MAX_FRAMES:
                self.frames.append((arrival, opus))

    def take_frames(self) -> list:
        with self.lock:
            self.finishing = True
            frames, self.frames = self.frames, []
        return frames


def _live_embed(take: _Take, note: str | None = None) -> discord.Embed:
    ends = int(time.time() + RECORD_MAX_SECONDS - (time.monotonic() - take.started))
    e = discord.Embed(
        title=f"🔴 Recording {take.user_name}…",
        description=(f"Talk away! Press **Stop** when you're done.\n"
                     f"Stops on its own <t:{ends}:R> (max {fmt_duration(RECORD_MAX_SECONDS)})."),
        color=_COLOR_LIVE,
    )
    if note:
        e.add_field(name="Heads up", value=note, inline=False)
    e.set_footer(text="Only your voice is recorded.")
    return e


def _status_embed(title: str, desc: str | None, color) -> discord.Embed:
    return discord.Embed(title=title, description=desc, color=color)


class _StopView(discord.ui.View):
    def __init__(self, cog: "VoiceMemo", take: _Take):
        super().__init__(timeout=None)
        self.cog = cog
        self.take = take

    @discord.ui.button(label="Stop", emoji="⏹️", style=discord.ButtonStyle.danger)
    async def stop_btn(self, interaction: discord.Interaction, _button: discord.ui.Button):
        perms = getattr(interaction.user, "guild_permissions", None)
        if (interaction.user.id != self.take.user_id
                and not (perms and perms.manage_messages)):
            return await interaction.response.send_message(
                f"❌ Only {self.take.user_name} can stop this recording.", ephemeral=True)
        await interaction.response.defer()
        await self.cog.finish(self.take, None)


class RecordingPlayButton(discord.ui.DynamicItem[discord.ui.Button],
                          template=r"rec:(?P<mode>play|rev)"):
    """Play / Play reversed. Stateless and persistent: the audio is read back
    from the message the button sits on."""

    def __init__(self, mode: str):
        reverse = mode == "rev"
        super().__init__(discord.ui.Button(
            label="Play reversed" if reverse else "Play",
            emoji="⏪" if reverse else "▶️",
            style=discord.ButtonStyle.secondary if reverse else discord.ButtonStyle.success,
            custom_id=_REVERSE_ID if reverse else _PLAY_ID,
        ))
        self.mode = mode

    @classmethod
    async def from_custom_id(cls, interaction: discord.Interaction,
                             item: discord.ui.Button, match: re.Match):
        return cls(match["mode"])

    async def callback(self, interaction: discord.Interaction) -> None:
        cog = interaction.client.get_cog("Record")
        if cog is None:
            return await interaction.response.send_message(
                "❌ Recording playback isn't loaded right now.", ephemeral=True)
        await cog.play_from_message(interaction, reverse=self.mode == "rev")


def _playback_view() -> discord.ui.View:
    view = discord.ui.View(timeout=None)
    view.add_item(RecordingPlayButton("play"))
    view.add_item(RecordingPlayButton("rev"))
    return view


class _InteractionCtx:
    """Just enough of a commands.Context for cogs.music._connect_to_author,
    so a button press joins voice exactly like a command would (receive-capable
    client, never yanked away from music playing in another channel)."""

    def __init__(self, interaction: discord.Interaction):
        self._i = interaction
        self.bot = interaction.client
        self.guild = interaction.guild
        self.author = interaction.user
        self.channel = interaction.channel

    @property
    def voice_client(self):
        return self.guild.voice_client

    async def send(self, content=None, **kwargs):
        return await self._i.followup.send(content, ephemeral=True, **kwargs)


# ── the cog ──────────────────────────────────────────────────────────────────

class VoiceMemo(commands.Cog, name="Record"):
    """Record yourself and play it back — forwards or reversed."""

    def __init__(self, bot: commands.Bot):
        self.bot = bot
        self._takes: dict[tuple[int, int], _Take] = {}

    async def cog_load(self) -> None:
        self.bot.add_dynamic_items(RecordingPlayButton)
        rec = self.bot.get_cog("Recording")
        if rec is not None:
            rec.subscribe(self._on_frame)

    async def cog_unload(self) -> None:
        self.bot.remove_dynamic_items(RecordingPlayButton)
        rec = self.bot.get_cog("Recording")
        if rec is not None:
            rec.unsubscribe(self._on_frame)
        for take in list(self._takes.values()):
            if take.timer is not None:
                take.timer.cancel()
        self._takes.clear()

    def _recording_cog(self):
        rec = self.bot.get_cog("Recording")
        if rec is not None:
            # Reloading `recording` builds a new cog: make sure we're on it.
            rec.subscribe(self._on_frame)
        return rec

    def recording_in(self, guild_id: int) -> bool:
        """Is anyone being recorded in this server? (The idle auto-leave asks.)"""
        return any(gid == guild_id for gid, _uid in self._takes)

    def _on_frame(self, guild_id, user_id, opus, seq, ts, ssrc, arrival) -> None:
        # Receive thread — must be cheap. One dict lookup per frame.
        take = self._takes.get((guild_id, user_id))
        if take is not None:
            take.add(arrival, opus)

    # ── /record ──────────────────────────────────────────────────────────────

    @commands.hybrid_command(
        name="record", aliases=["rec", "memo"],
        description="Record yourself in voice, then play it back (or reversed!)",
        help=(
            "I join your voice channel and record **you** (only you) until you "
            "press **Stop**. Then the recording is posted as an mp3 with two "
            "buttons: **Play** plays it through me in voice, **Play reversed** "
            "plays it backwards.\n\n"
            f"Takes stop on their own after {fmt_duration(RECORD_MAX_SECONDS)}, "
            "or if you leave the voice channel. Playback dips any music that's "
            "playing and brings it back after; `ttsstop` cuts it off.\n\n"
            "**Example**\n`record`"
        ),
    )
    async def record(self, ctx: commands.Context) -> None:
        if ctx.guild is None:
            return await ctx.send("❌ Recording only works in a server.")
        voice = ctx.author.voice
        if not voice or not voice.channel:
            return await ctx.send("❌ Join a voice channel first — I'll record you there.")
        key = (ctx.guild.id, ctx.author.id)
        if key in self._takes:
            return await ctx.send("❌ You're already being recorded — press **Stop** on that one first.")
        rec = self._recording_cog()
        if rec is None or voice_recv is None:
            return await ctx.send("❌ Voice recording isn't available on this bot "
                                  "(the recording module didn't load).")

        # Claim the slot before the (slow) voice connect so a double-tap can't
        # start two takes.
        take = _Take(ctx.guild.id, ctx.author.id, ctx.author.display_name,
                     voice.channel.id, ctx.channel)
        take.finishing = True                  # don't capture until we're live
        self._takes[key] = take
        try:
            await ctx.defer()
            from cogs.music import _connect_to_author
            vc = await _connect_to_author(ctx)
            if vc is None:
                self._takes.pop(key, None)
                return                          # it already explained why
            if self._takes.get(key) is not take:
                return                          # left voice while we were joining
            if (not isinstance(vc, voice_recv.VoiceRecvClient) or not vc.is_listening()
                    or rec.recorders.get(ctx.guild.id) is None):
                self._takes.pop(key, None)
                return await ctx.send("❌ I'm in voice but can't hear anyone right now "
                                      "— try again in a few seconds, or `leave` and retry.")
            if ctx.author.voice is None or ctx.author.voice.channel != vc.channel:
                self._takes.pop(key, None)
                return await ctx.send("❌ You left the voice channel.")

            note = None
            v = ctx.author.voice
            if v.self_mute or v.mute:
                note = "You're **muted** — unmute or I won't hear anything."
            elif v.self_deaf or v.deaf:
                note = "You're deafened — I'll still record you if your mic is on."

            take.started = time.monotonic()
            take.voice_channel_id = vc.channel.id
            with take.lock:
                take.finishing = False
            take.message = await ctx.send(embed=_live_embed(take, note),
                                          view=_StopView(self, take))
            take.timer = asyncio.create_task(self._auto_stop(take))
        except Exception:
            self._takes.pop(key, None)
            raise

    async def _auto_stop(self, take: _Take) -> None:
        await asyncio.sleep(RECORD_MAX_SECONDS)
        await self.finish(take, f"Hit the {fmt_duration(RECORD_MAX_SECONDS)} limit.")

    # ── stopping, encoding, posting ──────────────────────────────────────────

    async def finish(self, take: _Take, reason: str | None) -> None:
        """Stop a take and post it. Idempotent (Stop, the timer and a voice
        leave can all race to call this)."""
        if self._takes.get((take.guild_id, take.user_id)) is not take:
            return
        del self._takes[(take.guild_id, take.user_id)]
        if take.timer is not None and take.timer is not asyncio.current_task():
            take.timer.cancel()
        frames = take.take_frames()
        length = time.monotonic() - take.started

        await self._edit(take, embed=_status_embed(
            "⏳ Encoding…", f"Recorded {fmt_duration(max(1, int(length)))} — uploading in a sec.",
            _COLOR_BUSY), view=None)

        if not frames:
            return await self._edit(take, embed=_status_embed(
                "🔇 Didn't catch anything",
                (reason + "\n" if reason else "") +
                "I didn't hear you at all — check you're not muted and your "
                "mic is picked in Discord's voice settings, then try `record` again.",
                _COLOR_FAIL))

        workdir = tempfile.mkdtemp(prefix="record-", dir=settings.download_tmp)
        try:
            path, seconds = await asyncio.to_thread(_render_take, frames, workdir)
            await self._post(take, path, seconds, reason)
        except Exception as e:
            log.exception("record: render/upload failed in guild %s", take.guild_id)
            await self._edit(take, embed=_status_embed(
                "❌ Recording failed", str(e)[:300], _COLOR_FAIL))
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    async def _edit(self, take: _Take, **kwargs) -> bool:
        if take.message is None:
            return False
        try:
            await take.message.edit(**kwargs)
            return True
        except discord.HTTPException:
            return False

    async def _post(self, take: _Take, path: str, seconds: float, reason: str | None) -> None:
        size = os.path.getsize(path)
        guild = self.bot.get_guild(take.guild_id)
        limit = guild.filesize_limit if guild else 10 * 1024 * 1024
        stamp = time.strftime("%Y%m%d-%H%M%S")
        fname = f"recording-{_slug(take.user_name)}-{stamp}.mp3"
        desc = f"**{fmt_duration(max(1, round(seconds)))}** of {take.user_name}."
        if reason:
            desc += f"\n*{reason}*"
        embed = _status_embed(f"🎙️ {take.user_name}'s recording", desc, _COLOR_DONE)
        embed.set_footer(text="Play it through the bot in voice — forwards or backwards.")

        if size <= max(limit - 256 * 1024, 0):
            file = discord.File(path, filename=fname)
            if await self._edit(take, embed=embed, attachments=[file], view=_playback_view()):
                return
            # Slash follow-ups can't be edited once the interaction token runs
            # out — post a fresh message instead.
            await take.text_channel.send(embed=embed, file=discord.File(path, filename=fname),
                                         view=_playback_view())
            await self._done_elsewhere(take)
            return

        # Too big to attach (tiny boost-less limit): host it, link it in the
        # embed — the Play buttons read that link back.
        from cogs import downloads as dl
        url = await dl._upload_to_catbox(path)
        embed.url = url
        embed.description = f"{desc}\n[Download]({url})"
        if not await self._edit(take, embed=embed, view=_playback_view()):
            await take.text_channel.send(embed=embed, view=_playback_view())
            await self._done_elsewhere(take)

    async def _done_elsewhere(self, take: _Take) -> None:
        if take.message is not None:
            try:
                await take.message.delete()
            except discord.HTTPException:
                pass

    # ── voice changes ────────────────────────────────────────────────────────

    @commands.Cog.listener("on_voice_state_update")
    async def _voice_moved(self, member: discord.Member, before, after) -> None:
        if not self._takes:
            return
        gid = member.guild.id
        if self.bot.user is not None and member.id == self.bot.user.id:
            # The bot left or was moved: nobody's takes can continue.
            for take in [t for t in self._takes.values() if t.guild_id == gid]:
                if after.channel is None or after.channel.id != take.voice_channel_id:
                    await self.finish(take, "I left the voice channel.")
            return
        take = self._takes.get((gid, member.id))
        if take is not None and (after.channel is None
                                 or after.channel.id != take.voice_channel_id):
            await self.finish(take, "You left the voice channel.")

    # ── playback ─────────────────────────────────────────────────────────────

    async def play_from_message(self, interaction: discord.Interaction, *,
                                reverse: bool) -> None:
        guild = interaction.guild
        if guild is None:
            return await interaction.response.send_message(
                "❌ Playback only works in a server.", ephemeral=True)
        url = audio_url(interaction.message)
        if url is None:
            return await interaction.response.send_message(
                "❌ I can't find the audio on that message any more.", ephemeral=True)
        member = interaction.user
        if not isinstance(member, discord.Member) or not member.voice or not member.voice.channel:
            return await interaction.response.send_message(
                "❌ Join a voice channel first — I'll play it there.", ephemeral=True)
        vc = guild.voice_client
        if vc is not None and vc.is_connected() and vc.channel != member.voice.channel \
                and (vc.is_playing() or vc.is_paused()):
            return await interaction.response.send_message(
                f"❌ I'm busy in **{vc.channel.name}** — join that channel to hear it.",
                ephemeral=True)

        await interaction.response.defer(ephemeral=True, thinking=True)
        from cogs.music import _connect_to_author
        vc = await _connect_to_author(_InteractionCtx(interaction))
        if vc is None:
            return                              # it already explained why

        try:
            pcm = await _decode_for_playback(url, reverse)
        except Exception as e:
            log.warning("record playback decode failed: %s", e)
            return await interaction.followup.send(
                f"❌ Couldn't load that recording: {str(e)[:200]}", ephemeral=True)
        if not pcm:
            return await interaction.followup.send(
                "❌ That recording is empty.", ephemeral=True)

        tts_cog = self.bot.get_cog("TTS")
        if tts_cog is not None and hasattr(tts_cog, "play_pcm"):
            queued = tts_cog.play_pcm(guild, pcm, interaction.channel)
        elif not vc.is_playing() and not vc.is_paused():
            import io
            vc.play(discord.PCMAudio(io.BytesIO(pcm)))
            queued = True
        else:
            queued = False
        if not queued:
            return await interaction.followup.send(
                "❌ Too much is queued to play right now — try again in a moment.",
                ephemeral=True)
        what = "backwards ⏪" if reverse else "▶️"
        await interaction.followup.send(
            f"Playing it {what} in **{vc.channel.name}** "
            f"({fmt_duration(max(1, round(pcm_seconds(pcm))))}). `ttsstop` cuts it off.",
            ephemeral=True)


def _slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")
    return (s or "user")[:32]


def _render_take(frames: list, workdir: str) -> tuple[str, float]:
    """Frames → mono mp3. Runs in a worker thread. Returns (path, seconds)."""
    from discord.opus import Decoder
    import subprocess

    decoder = Decoder()
    pcm = frames_to_pcm(frames, lambda o: decoder.decode(o, fec=False))
    if not pcm:
        raise RuntimeError("no decodable audio")
    wav = os.path.join(workdir, "take.wav")
    with wave.open(wav, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)
    out = os.path.join(workdir, "take.mp3")
    # Mono VBR ~130 kbps: a voice track loses nothing, the file stays small,
    # and libmp3lame encodes minutes of audio in well under a second.
    proc = subprocess.run(
        ["ffmpeg", "-y", "-nostdin", "-loglevel", "error", "-i", wav,
         "-ac", "1", "-c:a", "libmp3lame", "-q:a", "4", out],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=120,
    )
    if proc.returncode != 0 or not os.path.exists(out) or os.path.getsize(out) == 0:
        lines = (proc.stderr or b"").decode(errors="replace").strip().splitlines()
        raise RuntimeError(lines[-1][:300] if lines else "ffmpeg failed")
    return out, pcm_seconds(pcm)


async def _decode_for_playback(src: str, reverse: bool) -> bytes:
    proc = await asyncio.create_subprocess_exec(
        *playback_cmd(src, reverse),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=60)
    except asyncio.TimeoutError:
        proc.kill()
        raise RuntimeError("timed out loading the audio")
    if proc.returncode != 0:
        lines = (err or b"").decode(errors="replace").strip().splitlines()
        raise RuntimeError(lines[-1][:200] if lines else "ffmpeg failed")
    return out


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(VoiceMemo(bot))
