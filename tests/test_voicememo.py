"""`record` — capture timeline, playback decode (incl. reverse), take lifecycle."""
from __future__ import annotations

import array
import asyncio
import os
import shutil
import subprocess
import types
from unittest import mock

import pytest

from cogs import voicememo as vm
from cogs.recording import FRAME_BYTES, FRAME_SECONDS, SILENCE_FRAME

HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _tone_frame(level: int) -> bytes:
    """One 20 ms stereo frame where every sample is `level` (a marker)."""
    return array.array("h", [level] * (FRAME_BYTES // 2)).tobytes()


def _decode(opus: bytes) -> bytes:
    # Fake decoder: the "opus" is a 1-byte marker → a frame at that level.
    if opus == b"bad":
        raise ValueError("corrupt")
    return _tone_frame(opus[0])


def test_empty_take_is_empty():
    assert vm.frames_to_pcm([], _decode) == b""


def test_trims_dead_air_and_keeps_pauses():
    t0 = 100.0
    frames = [(t0, b"\x01"), (t0 + 0.02, b"\x02"),
              (t0 + 1.02, b"\x03")]            # a 1 s pause before the 3rd word
    pcm = vm.frames_to_pcm(frames, _decode)
    n = len(pcm) // FRAME_BYTES
    # 2 frames + ~49 silence + 1 frame — starts on the first word, ends on the last.
    assert 50 <= n <= 53
    assert pcm[:FRAME_BYTES] == _tone_frame(1)
    assert pcm[-FRAME_BYTES:] == _tone_frame(3)
    assert pcm[2 * FRAME_BYTES:3 * FRAME_BYTES] == SILENCE_FRAME


def test_bursty_arrival_does_not_add_gaps():
    # Late packets arriving in a clump must just play back to back.
    frames = [(10.0 + i * 0.001, b"\x05") for i in range(10)]
    pcm = vm.frames_to_pcm(frames, _decode)
    assert len(pcm) == 10 * FRAME_BYTES
    assert SILENCE_FRAME not in [pcm[i:i + FRAME_BYTES]
                                 for i in range(0, len(pcm), FRAME_BYTES)]


def test_corrupt_frame_becomes_silence():
    pcm = vm.frames_to_pcm([(1.0, b"\x01"), (1.02, b"bad"), (1.04, b"\x02")], _decode)
    assert pcm[FRAME_BYTES:2 * FRAME_BYTES] == SILENCE_FRAME
    assert vm.pcm_seconds(pcm) == pytest.approx(3 * FRAME_SECONDS)


def test_take_cap_and_finishing():
    take = vm._Take(1, 2, "Benji", 3, None)
    with mock.patch.object(vm, "_MAX_FRAMES", 3):
        for i in range(5):
            take.add(float(i), b"x")
        assert len(take.frames) == 3
        got = take.take_frames()
        assert len(got) == 3
        take.add(9.0, b"x")                    # after Stop: ignored
        assert take.frames == []


def test_frame_routing_only_records_the_requester():
    cog = vm.VoiceMemo(types.SimpleNamespace())
    take = vm._Take(1, 2, "Benji", 3, None)
    cog._takes[(1, 2)] = take
    cog._on_frame(1, 2, b"a", 0, 0, 0, 5.0)
    cog._on_frame(1, 99, b"b", 0, 0, 0, 5.0)   # someone else talking
    cog._on_frame(7, 2, b"c", 0, 0, 0, 5.0)    # same user, other server
    assert take.frames == [(5.0, b"a")]


def test_playback_cmd_reverse_flag():
    fwd = vm.playback_cmd("x.mp3", False)
    rev = vm.playback_cmd("x.mp3", True)
    assert "areverse" not in fwd
    assert rev[rev.index("-af") + 1] == "areverse"
    assert rev[-1] == "pipe:1" and "s16le" in rev


def test_audio_url_prefers_attachment_then_embed_link():
    att = types.SimpleNamespace(content_type="audio/mpeg", filename="r.mp3", url="https://cdn/r.mp3")
    emb = types.SimpleNamespace(url="https://files.catbox.moe/x.mp3")
    assert vm.audio_url(types.SimpleNamespace(attachments=[att], embeds=[emb])) == "https://cdn/r.mp3"
    assert vm.audio_url(types.SimpleNamespace(attachments=[], embeds=[emb])) == emb.url
    assert vm.audio_url(types.SimpleNamespace(attachments=[], embeds=[])) is None
    assert vm.audio_url(None) is None


def test_button_custom_ids_round_trip():
    async def go():
        play = vm.RecordingPlayButton("play")
        rev = vm.RecordingPlayButton("rev")
        assert play.item.custom_id == "rec:play"
        assert rev.item.custom_id == "rec:rev"
        m = vm.RecordingPlayButton.__discord_ui_compiled_template__.fullmatch("rec:rev")
        again = await vm.RecordingPlayButton.from_custom_id(None, rev.item, m)
        assert again.mode == "rev"
    asyncio.run(go())


def test_finish_is_idempotent_and_reports_silence():
    async def go():
        cog = vm.VoiceMemo(types.SimpleNamespace(get_guild=lambda _id: None))
        take = vm._Take(1, 2, "Benji", 3, None)
        take.message = mock.AsyncMock()
        cog._takes[(1, 2)] = take
        await asyncio.gather(cog.finish(take, None), cog.finish(take, "again"))
        titles = [c.kwargs["embed"].title for c in take.message.edit.await_args_list]
        assert titles == ["⏳ Encoding…", "🔇 Didn't catch anything"]
        assert cog._takes == {}
    asyncio.run(go())


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_render_and_reverse_round_trip(tmp_path):
    """Real Opus → mp3 → PCM, forwards and reversed: the reversed decode is
    the forward one back to front."""
    from discord.opus import Encoder, is_loaded
    if not is_loaded():
        try:
            Encoder()                           # loads libopus if it can
        except Exception:
            pytest.skip("libopus not available")
    enc = Encoder()
    # 0.5 s quiet, then 0.5 s loud: easy to tell which end is which.
    frames = []
    for i in range(50):
        level = 300 if i < 25 else 12000
        tone = array.array("h", [level if (j // 2) % 20 < 10 else -level
                                 for j in range(FRAME_BYTES // 2)]).tobytes()
        frames.append((i * FRAME_SECONDS, enc.encode(tone, Encoder.SAMPLES_PER_FRAME)))

    path, seconds = vm._render_take(frames, str(tmp_path))
    assert os.path.getsize(path) > 0
    assert seconds == pytest.approx(1.0, abs=0.05)

    def pcm(reverse):
        return subprocess.run(vm.playback_cmd(path, reverse), capture_output=True,
                              check=True).stdout

    def loudness(chunk):
        a = array.array("h", chunk)
        return sum(abs(x) for x in a) / max(1, len(a))

    fwd, rev = pcm(False), pcm(True)
    assert abs(len(fwd) - len(rev)) <= FRAME_BYTES * 2
    half = len(fwd) // 2 // 4 * 4
    assert loudness(fwd[:half]) < loudness(fwd[half:])     # quiet → loud
    assert loudness(rev[:half]) > loudness(rev[half:])     # loud → quiet


def test_recording_in_tracks_active_takes():
    cog = vm.VoiceMemo(types.SimpleNamespace())
    assert not cog.recording_in(1)
    cog._takes[(1, 2)] = vm._Take(1, 2, "Benji", 3, None)
    assert cog.recording_in(1) and not cog.recording_in(5)
