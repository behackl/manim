"""Run with PYTHONPATH=web/py python -m pytest web/tests."""
import struct

import pytest

from manim_web import run


def render(body):
    source = "from manim import *\nclass Test(Scene):\n def construct(self):\n"
    source += "\n".join(f"  {line}" for line in body.splitlines())
    packets = []
    result = run(source, None, packets.append, frame_rate=30)
    assert "error" not in result, result.get("error")
    assert result["frames"] == len(packets)
    return result, packets


def ops(packet):
    assert packet[:4] == b"MNMW"
    offset = 8
    while offset < len(packet):
        tag, _, length = struct.unpack_from("<HHI", packet, offset)
        yield tag, packet[offset + 8 : offset + 8 + length]
        offset += 8 + length


def test_packet_clock_preserves_frozen_waits_and_skipped_plays():
    result, packets = render(
        "self.play(Create(Square()), run_time=.23)\n"
        "self.wait(.5)\n"
        "self.next_section('skip', skip_animations=True)\n"
        "self.play(Create(Circle()), run_time=.21)\n"
        "self.next_section('resume')\n"
        "self.wait(.1)"
    )
    assert len(packets) == 9
    assert result["spans"][-2:] == [(7, 15, 7), (29, 3, 8)]
    assert result["timeline"]["duration"] == pytest.approx(32 / 30)
    assert result["timeline"]["entries"][3]["skipped"]


def test_checkpoint_redefines_unchanged_geometry():
    result, packets = render(
        "self.add(Square())\n"
        "self.wait(2.1, frozen_frame=False)"
    )
    assert len(packets) == 63
    checkpoint = result["checkpoint_every"]
    assert checkpoint == 60
    assert 1 not in [tag for tag, _ in ops(packets[checkpoint - 1])]
    assert 1 in [tag for tag, _ in ops(packets[checkpoint])]
