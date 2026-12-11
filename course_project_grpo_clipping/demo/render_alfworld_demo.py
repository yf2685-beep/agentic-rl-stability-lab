#!/usr/bin/env python3
"""Render a schematic ALFWorld replay from one recorded validation episode.

The actions and observation summaries are grounded in alfworld_episode.json.
Room geometry, movement paths and timing are illustrative, not simulator video.
Requires Pillow >= 10.4. No model, simulator, network or cluster access is used.
"""
from functools import lru_cache
from pathlib import Path
import argparse
import json
import math

from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parents[1]
W, H = 1200, 770
BG, PANEL, LINE = '#0b1220', '#141f31', '#293951'
WHITE, MUTED = '#ecf3ff', '#a5b7ce'
TEAL, GOLD, LILAC = '#53dccc', '#ffce73', '#b8a2ff'
INTRO, STEP_FRAMES, END = 16, (32, 32, 40, 32), 24
TOTAL = INTRO + sum(STEP_FRAMES) + END
FRAME_MS = 80
START, TABLE, TARGET = (420, 495), (383, 440), (570, 470)
MUG_ORIGIN, MUG_TARGET = (282, 385), (650, 398)
EXPECTED = [
    'go to diningtable 1', 'take mug 1 from diningtable 1',
    'go to sidetable 1', 'move mug 1 to sidetable 1',
]


@lru_cache(maxsize=None)
def font(size, bold=False, mono=False, supplied=None):
    candidates = [supplied] if supplied else []
    if mono:
        candidates += ['/System/Library/Fonts/Menlo.ttc',
                       '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
                       'C:/Windows/Fonts/consola.ttf']
    else:
        candidates += [
            '/System/Library/Fonts/Supplemental/Arial' + (' Bold' if bold else '') + '.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans' + ('-Bold' if bold else '') + '.ttf',
            'C:/Windows/Fonts/arial' + ('bd' if bold else '') + '.ttf',
        ]
    for name in candidates:
        if name and Path(name).is_file():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default(size=size)


def smooth(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def mix(a, b, t):
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def route_position(route, t):
    lengths = [math.dist(a, b) for a, b in zip(route, route[1:])]
    remaining = max(0.0, min(1.0, t)) * sum(lengths)
    visited = [route[0]]
    for a, b, length in zip(route, route[1:], lengths):
        if remaining <= length:
            pos = mix(a, b, remaining / length if length else 1.0)
            return pos, visited + [pos]
        visited.append(b)
        remaining -= length
    return route[-1], route


def arc(a, b, t, height=60):
    x, y = mix(a, b, t)
    return x, y - math.sin(math.pi * t) * height


def moment(index):
    if index < INTRO:
        return -1, index / max(1, INTRO - 1)
    remaining = index - INTRO
    for step, length in enumerate(STEP_FRAMES):
        if remaining < length:
            return step, remaining / (length - 1)
        remaining -= length
    return 4, remaining / max(1, END - 1)


def tick(draw, x, y, color=TEAL, size=12):
    draw.line([(x, y + size * .5), (x + size * .35, y + size),
               (x + size, y)], fill=color, width=3)


def mug(draw, center, color=GOLD, scale=1.0):
    x, y = center
    def box(a, b, c, d):
        return x + a * scale, y + b * scale, x + c * scale, y + d * scale
    width = max(2, round(3 * scale))
    draw.ellipse(box(5, -8, 20, 9), outline=color, width=width)
    draw.rounded_rectangle(box(-12, -11, 10, 14), radius=round(5 * scale), fill=color)
    draw.ellipse(box(-12, -15, 10, -5), fill=color)
    draw.ellipse(box(-8, -12, 6, -7), fill='#725d38' if color == GOLD else LINE)
    draw.line([mix((x - 7 * scale, y - 1 * scale), (x - 7 * scale, y + 9 * scale), 0),
               (x - 7 * scale, y + 9 * scale)], fill='#fff0c8' if color == GOLD else MUTED,
              width=max(1, round(2 * scale)))


def bot(draw, center, index):
    x, y = center
    draw.ellipse((x - 23, y - 18, x + 24, y + 25), fill='#08101b')
    radius = 23 + 2 * math.sin(index * .22)
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline='#2b6b71', width=2)
    draw.ellipse((x - 18, y - 18, x + 18, y + 18), fill=TEAL)
    draw.rounded_rectangle((x - 12, y - 8, x + 12, y + 8), radius=5, fill=BG)
    for eye in (-5, 5):
        draw.ellipse((x + eye - 2, y - 3, x + eye + 2, y + 1), fill=WHITE)
    draw.line([(x, y - 18), (x, y - 24)], fill=TEAL, width=2)
    draw.ellipse((x - 3, y - 27, x + 3, y - 21), fill=TEAL)


def text_lines(draw, text, x, y, selected_font, width, color=WHITE, spacing=5):
    words, lines, current = text.split(), [], ''
    for word in words:
        candidate = (current + ' ' + word).strip()
        if current and draw.textlength(candidate, font=selected_font) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    for line in lines:
        draw.text((x, y), line, font=selected_font, fill=color)
        y += selected_font.size + spacing
    return y


def draw_frame(index, episode, font_path=None):
    image = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(image)
    f = lambda size, bold=False: font(size, bold, supplied=font_path)
    stage, q = moment(index)
    action_t = smooth((q - .14) / .52)
    complete = stage == 4 or (stage == 3 and action_t >= 1)
    observed_table = stage > 0 or (stage == 0 and action_t >= 1)
    carrying = (stage == 1 and action_t >= 1) or stage == 2 or (stage == 3 and action_t < 1)
    done = 4 if complete else max(0, stage) + (1 if stage >= 0 and action_t >= 1 else 0)

    # Project header and persistent attribution.
    d.text((28, 25), 'Agentic RL Stability Lab', font=f(34, True), fill=WHITE)
    d.text((30, 69), 'ALFWORLD  /  OBSERVE  >  ACT  >  COMPLETE THE GOAL', font=f(14), fill=TEAL)
    d.rounded_rectangle((970, 29, 1172, 64), radius=9, fill=LINE)
    d.text((988, 39), 'RECORDED TASK REPLAY', font=f(13, True), fill=GOLD)

    d.rounded_rectangle((28, 104, 1172, 184), radius=15, fill=PANEL, outline=LINE)
    d.text((50, 116), 'TASK / PICK AND PLACE', font=f(13, True), fill=GOLD)
    d.text((50, 140), episode['task']['display'], font=f(27, True), fill=WHITE)
    if complete:
        d.rounded_rectangle((876, 123, 1149, 163), radius=10, fill='#163c38', outline=TEAL)
        tick(d, 895, 137)
        d.text((922, 133), 'TASK COMPLETED', font=f(18, True), fill=TEAL)
    else:
        d.text((879, 121), 'ONE GOAL  /  FOUR ACTIONS', font=f(13), fill=MUTED)
        for i in range(4):
            x = 879 + i * 69
            d.rounded_rectangle((x, 151, x + 57, 160), radius=4,
                                fill=TEAL if i < done else LINE)

    # Room panel: observed furniture, deliberately schematic geometry.
    d.rounded_rectangle((28, 205, 759, 612), radius=16, fill=PANEL, outline=LINE)
    d.text((49, 222), 'ROOM SCHEMATIC', font=f(14, True), fill=MUTED)
    d.ellipse((540, 225, 550, 235), fill=TEAL)
    d.text((558, 222), 'agent', font=f(13), fill=MUTED)
    d.ellipse((626, 225, 636, 235), fill=GOLD)
    d.text((644, 222), 'mug 1', font=f(13), fill=MUTED)
    d.rounded_rectangle((49, 253, 739, 555), radius=12, fill='#101b2c', outline=LINE, width=2)
    for x in range(66, 731, 24):
        for y in range(269, 546, 24):
            d.ellipse((x, y, x + 1, y + 1), fill='#243149')

    # Bed, drawers, bin and a second side table are visible in the initial text.
    d.rounded_rectangle((586, 272, 715, 322), radius=8, fill='#233148')
    d.rounded_rectangle((596, 280, 623, 314), radius=5, fill='#35455b')
    d.text((638, 287), 'bed 1', font=f(14), fill=MUTED)
    for i in range(4):
        y = 280 + i * 28
        d.rounded_rectangle((65, y, 113, y + 24), radius=4, fill='#26374b')
        d.line((83, y + 11, 95, y + 11), fill='#536780', width=2)
    d.text((62, 398), 'drawers', font=f(12), fill=MUTED)
    d.rounded_rectangle((79, 484, 107, 520), radius=6, fill='#26374b')
    d.line((77, 484, 110, 484), fill='#536780', width=3)
    d.text((82, 529), 'bin', font=f(12), fill=MUTED)
    d.rounded_rectangle((423, 276, 504, 315), radius=8, fill='#26374b')
    d.text((421, 322), 'sidetable 2', font=f(13), fill=MUTED)

    # Dining table and the agent's chosen target.
    for x in (174, 270):
        d.rounded_rectangle((x, 331, x + 36, 345), radius=5, fill='#30445c')
        d.rounded_rectangle((x, 451, x + 36, 465), radius=5, fill='#30445c')
    d.rounded_rectangle((137, 347, 353, 450), radius=15, fill='#2b4055',
                        outline=TEAL if stage in (0, 1) else '#436079', width=2)
    d.text((168, 319), 'diningtable 1', font=f(16, True), fill=WHITE)
    d.rounded_rectangle((600, 376, 704, 432), radius=10, fill='#3a3c40',
                        outline=TEAL if complete else GOLD, width=3)
    d.text((591, 347), 'sidetable 1', font=f(16, True), fill=GOLD)
    d.text((611, 439), 'TARGET', font=f(12, True), fill=TEAL if complete else GOLD)

    approach = [START, (383, 495), TABLE]
    transfer = [TABLE, (433, 477), TARGET]
    d.line(approach, fill='#293e52', width=2)
    d.line(transfer, fill='#293e52', width=2)
    pos = START
    if stage == 0:
        pos, route = route_position(approach, action_t)
        d.line(route, fill=TEAL, width=4)
    elif stage in (1, 2, 3, 4):
        pos = TABLE
        d.line(approach, fill='#285254', width=3)
        if stage == 2:
            pos, route = route_position(transfer, action_t)
            d.line(route, fill=TEAL, width=4)
        elif stage >= 3:
            pos = TARGET
            d.line(transfer, fill='#285254', width=3)
    bot(d, pos, index)

    if observed_table:
        mug(d, (187, 380), color='#8396aa', scale=.72)
        mug(d, (232, 423), color='#8396aa', scale=.72)
        if stage <= 0:
            mug(d, MUG_ORIGIN)
            d.text((265, 408), 'mug 1', font=f(13), fill=GOLD)
        elif stage == 1:
            held = (pos[0] + 29, pos[1] - 20)
            mug(d, arc(MUG_ORIGIN, held, action_t), scale=1 - .17 * action_t)
        elif stage == 2:
            mug(d, (pos[0] + 29, pos[1] - 20), scale=.83)
        elif stage == 3:
            held = (pos[0] + 29, pos[1] - 20)
            mug(d, arc(held, MUG_TARGET, action_t, 38), scale=.83 + .17 * action_t)
        else:
            mug(d, MUG_TARGET)
    else:
        d.ellipse((267, 371, 296, 400), outline='#536780', width=2)
        d.text((278, 374), '?', font=f(18, True), fill=MUTED)
    if complete:
        d.ellipse((625, 371, 676, 425), outline=TEAL, width=2)
        tick(d, 690, 362, size=14)

    d.rounded_rectangle((49, 566, 739, 598), radius=8, fill='#1c2b40')
    d.text((62, 576), 'INVENTORY', font=f(12, True), fill=MUTED)
    d.text((164, 573), 'mug 1' if carrying else 'empty', font=f(16, True), fill=GOLD if carrying else WHITE)
    status = 'mug delivered' if complete else 'carrying the mug' if carrying else 'observe and act'
    d.text((486, 575), status, font=f(14), fill=TEAL if complete else MUTED)

    # Exact recorded actions, with a simple three-part agent loop.
    d.rounded_rectangle((779, 205, 1172, 612), radius=16, fill=PANEL, outline=LINE)
    d.text((800, 222), 'AGENT ACTIONS', font=f(14, True), fill=MUTED)
    d.text((1095, 222), str(done) + ' / 4', font=f(14, True), fill=TEAL)
    for i, step in enumerate(episode['steps']):
        y = 255 + i * 69
        active = stage == i and not complete
        finished = i < done
        fill = '#16312f' if finished else '#21364a' if active else '#172438'
        border = TEAL if active else '#28514b' if finished else LINE
        d.rounded_rectangle((798, y, 1154, y + 59), radius=10, fill=fill, outline=border, width=2 if active else 1)
        if finished:
            tick(d, 813, y + 14, size=10)
        else:
            d.text((811, y + 12), str(i + 1).zfill(2), font=f(14, True), fill=TEAL if active else MUTED)
        d.text((843, y + 9), step['title'], font=f(17, True), fill=WHITE if active or finished else MUTED)
        d.text((843, y + 34), step['action'], font=font(13, mono=True), fill=TEAL if active else MUTED)
    mode = 2 if complete else 0 if stage < 0 or q < .14 else 1 if q < .66 else 2
    for i, label in enumerate(('OBSERVE', 'ACT', 'FEEDBACK')):
        x = 800 + i * 119
        d.rounded_rectangle((x, 554, x + 110, 589), radius=8,
                            fill=LINE if mode == i else '#111c2e',
                            outline=TEAL if mode == i else '#24344b', width=2)
        width = d.textlength(label, font=f(12, True))
        d.text((x + (110 - width) / 2, 565), label, font=f(12, True), fill=WHITE if mode == i else MUTED)

    # Feedback is shortened for the display; the final message is the outcome.
    if complete:
        heading = 'EXPORTED EPISODE OUTCOME'
        feedback = 'Goal achieved. Mug placed on the side table. Episode score: +10.'
        color = TEAL
    elif stage < 0:
        heading = 'INITIAL OBSERVATION / SUMMARY'
        feedback = 'A room with a dining table, two side tables and other furniture. Find a mug.'
        color = LILAC
    elif q < .66:
        heading = 'ACTION ' + str(stage + 1) + ' / 4'
        feedback = episode['steps'][stage]['action']
        color = TEAL
    else:
        heading = 'ENVIRONMENT FEEDBACK / SHORTENED'
        feedback = episode['steps'][stage]['feedback_display']
        color = LILAC
    d.rounded_rectangle((28, 630, 1172, 724), radius=15, fill=PANEL, outline=TEAL if complete else LINE)
    d.text((50, 644), heading, font=f(13, True), fill=color)
    text_lines(d, feedback, 50, 670, f(21), 1100, WHITE)
    d.text((30, 742), 'Recorded 4B CISPO-SM smoke  |  Illustrative room layout and timing  |  Not simulator footage',
           font=f(13), fill=MUTED)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, default=Path(__file__).with_name('alfworld_episode.json'))
    parser.add_argument('--output', type=Path, default=BASE / 'docs/assets/alfworld-task-demo.gif')
    parser.add_argument('--poster', type=Path, default=BASE / 'docs/assets/alfworld-task-demo.png')
    parser.add_argument('--contact-sheet', type=Path)
    parser.add_argument('--font', help='Optional TrueType font for the display text')
    args = parser.parse_args()
    episode = json.loads(args.episode.read_text())
    if [s['action'] for s in episode['steps']] != EXPECTED:
        raise ValueError('This scene is designed for the documented four-action mug episode.')
    if episode['outcome']['exported_episode_score'] != 10:
        raise ValueError('The demonstration requires the recorded successful episode.')

    frames = [draw_frame(i, episode, args.font) for i in range(TOTAL)]
    # A shared palette prevents frame-to-frame color flicker.
    sample = Image.new('RGB', (W * 2, H * 2), BG)
    selection = (47, 79, 101, TOTAL - 1)
    for cell, index in enumerate(selection):
        sample.paste(frames[index], ((cell % 2) * W, (cell // 2) * H))
    palette = sample.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    encoded = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded[0].save(args.output, save_all=True, append_images=encoded[1:],
                    duration=FRAME_MS, loop=0, optimize=True, disposal=1)
    args.poster.parent.mkdir(parents=True, exist_ok=True)
    frames[-1].save(args.poster)
    if args.contact_sheet:
        args.contact_sheet.parent.mkdir(parents=True, exist_ok=True)
        sample.save(args.contact_sheet)
    with Image.open(args.output) as animation:
        duration = 0
        for i in range(animation.n_frames):
            animation.seek(i)
            duration += animation.info.get('duration', 0)
        result = {'gif': str(args.output), 'bytes': args.output.stat().st_size,
                  'size': list(animation.size), 'frames': animation.n_frames,
                  'duration_seconds': duration / 1000, 'loop': animation.info.get('loop')}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
