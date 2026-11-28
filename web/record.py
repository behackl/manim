"""Record a manim scene as render packets: frames.bin (u32 length + packet each)."""
import struct, sys
import numpy as np
from manim import *
from manim.renderer.frame import FrameBuilder
from manim.renderer.wgpu.convert import Converter, NativeOptions, native_config
from manim.renderer.wgpu import wire

W, H, FPS, SECONDS = 960, 540, 30, 6
builder = FrameBuilder(W, H)
converter = Converter(wire)
writer = wire.PacketWriter()
options = NativeOptions()

square = Square(side_length=2, fill_opacity=1).set_fill([BLUE, TEAL]).set_stroke(WHITE, 6)
circle = Circle(radius=1.2, color=PINK, fill_opacity=0.6).shift(RIGHT * 3)
tri = Triangle(color=YELLOW, fill_opacity=0.9).scale(1.1).shift(LEFT * 3.5)
dots = VGroup(*[Dot(radius=0.06, color=interpolate_color(BLUE, PINK, i / 59)) for i in range(60)])
title = VGroup(*[Rectangle(width=0.25, height=0.25, fill_opacity=1, stroke_width=0,
                           color=interpolate_color(ORANGE, PURPLE, i / 11)) for i in range(12)]).arrange(RIGHT, buff=0.08).to_edge(UP, buff=0.4)
mobs = [square, circle, tri, dots, title]

out = open(sys.argv[1], "wb")
total = 0
for frame in range(FPS * SECONDS):
    t = frame / FPS
    square.rotate(0.03)
    circle.move_to([3 * np.cos(t), 1.2 * np.sin(2 * t), 0])
    tri.rotate(-0.05).set_fill(interpolate_color(YELLOW, GREEN, 0.5 + 0.5 * np.sin(2 * t)))
    for i, d in enumerate(dots):
        x = -6 + 12 * i / 59
        d.move_to([x, -2.6 + 0.35 * np.sin(2.5 * t + x), 0])
    for i, r in enumerate(title):
        r.set_opacity(0.4 + 0.6 * (0.5 + 0.5 * np.sin(4 * t - i * 0.5)))
    nodes, config = builder.build(Camera(), mobs)
    root, shapes = converter.root(nodes, config)
    packet = writer.packet(root, native_config(config, options, shapes), converter.overlay)
    out.write(struct.pack("<I", len(packet)) + packet)
    total += len(packet)
out.close()
print(f"{FPS * SECONDS} frames, {total / 1e6:.2f} MB, first {len(open(sys.argv[1],'rb').read(8))} ...")
