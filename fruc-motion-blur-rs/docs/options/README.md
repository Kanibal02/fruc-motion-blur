# What the options do

The pictures come from real recordings. Sliders are shown in steps, from **1/6** (lowest) to **6/6**
(highest), so you can see where a change stops being worth it. In the program, point at an option for
a short text and one comparison; the button in it, or the "i" beside the option, opens its section here.

**In a hurry?** Use **Flow blur**, pick **Short** or **Long** on the Blur tab, then **Speed**, **Balanced** or
**Quality**, and leave the rest alone. The mark on every slider is the value of your preset; click it
to go back.

| Original | Short | Long |
| --- | --- | --- |
| ![Original frame](original.jpg) | ![Short](blur-amount-100.jpg) | ![Long](blur-amount-200.jpg) |
| no blur | clear, natural blur | strong, extra smooth |

## Speed, Balanced, Quality

How much time the program takes for each picture. This is one frame of a very fast turn, the hardest
kind there is; in calmer scenes all three look alike.

| Speed | Balanced | Quality |
| --- | --- | --- |
| ![Speed](mode-speed.jpg) | ![Balanced](mode-balanced.jpg) | ![Quality](mode-quality.jpg) |
| about a third less time | the normal setting | 3 to 5 times the time |
| rougher patches where the motion is too fast to follow | a few patches | one smooth streak |

Quality lets a neural network ([RIFE](https://github.com/hzwer/Practical-RIFE)) draw the pictures between
your frames and uses them wherever the normal way is unsure of the motion: garbled spots, and the halo
around things you hold in front of fast scenery. In 4K it uses about 3.5 GB of video memory; without
enough, the clip is rendered as Balanced and the log says so.

## Blur amount

How long the trail behind everything that moves is. 100% is what a camera records when its shutter
stays open for the whole frame. Above that, neighbouring frames flow into each other.

| **1/6**: 25% | **2/6**: 50% | **3/6**: 75% |
| --- | --- | --- |
| ![25%](blur-amount-25.jpg) | ![50%](blur-amount-50.jpg) | ![75%](blur-amount-75.jpg) |
| **4/6**: 100% (Short) | **5/6**: 150% | **6/6**: 200% (Long) |
| ![100% (Short)](blur-amount-100.jpg) | ![150%](blur-amount-150.jpg) | ![200% (Long)](blur-amount-200.jpg) |

- Clips at 30 fps move twice as far per frame as clips at 60 fps, so their trails are twice as long
  already. 100% is usually enough there.
- Phone videos have the blur of the phone's own shutter in them. Try 50%.

## Samples

How many pictures at most are mixed along the trail. Too few and a long trail shows steps instead
of being smooth; more take longer. Only fast parts of the picture use the full number.

| **1/5**: 16 | **2/5**: 24 | **3/5**: 32 |
| --- | --- | --- |
| ![16](samples-16.jpg) | ![24](samples-24.jpg) | ![32](samples-32.jpg) |
| **4/5**: 48 | **5/5**: 64 |  |
| ![48](samples-48.jpg) | ![64](samples-64.jpg) |  |

These are small details, enlarged, at 200% blur and without dithering, where it shows the most: 16 leaves
a fine pattern, from 24 on they are hard to tell apart. Short uses 32, Long uses 48 (Speed: 24). The
slider also has no more than these five values.

## Weighting

How much each moment of the trail counts.

| Box | Tent | Gaussian |
| --- | --- | --- |
| ![Box](blur-amount-200.jpg) | ![Tent](weighting-tent.jpg) | ![Gaussian](weighting-gaussian.jpg) |
| all the same: the strongest blur | fades out towards both ends | the softest |

## HUD sensitivity

"Keep HUD and overlays sharp" finds what stands still while the game moves (health bar, menu,
crosshair, webcam) and leaves it out of the blur.

| Original | Protection off | Protection on |
| --- | --- | --- |
| ![Original](hud-original.jpg) | ![Off](hud-off.jpg) | ![On](hud-on.jpg) |

The sensitivity decides how easily something counts as HUD; 50% is normal. Most clips look nearly the
same from 0% to 100%. This is one of the few spots where it shows, a small key display, greatly enlarged,
whose letters light up. The higher the setting, the shorter the smear under the "A":

| **1/6**: 0% | **2/6**: 20% | **3/6**: 40% |
| --- | --- | --- |
| ![0%](hud-sensitivity-0.jpg) | ![20%](hud-sensitivity-20.jpg) | ![40%](hud-sensitivity-40.jpg) |
| **4/6**: 60% | **5/6**: 80% | **6/6**: 100% |
| ![60%](hud-sensitivity-60.jpg) | ![80%](hud-sensitivity-80.jpg) | ![100%](hud-sensitivity-100.jpg) |

- A part of your HUD gets smeared: raise it.
- Pieces of the scenery stay sharp although they move: lower it.

## AI Masking

Experimental. The normal protection looks for what stands still. This looks at the picture instead: a small
neural network that has learned from recordings of many games what a game's UI looks like. So it also finds
menus that just opened, maps that turn, and numbers that change.

| Original | Normal protection | AI Masking |
| --- | --- | --- |
| ![Original](ai-panel-original.jpg) | ![Normal](ai-panel-off.jpg) | ![AI Masking](ai-panel-on.jpg) |
| a panel that just opened | the old one shines through and it smears | clean at once |
| ![Original](ai-radar-original.jpg) | ![Normal](ai-radar-off.jpg) | ![AI Masking](ai-radar-on.jpg) |
| a radar that turns | the map on it is gone | the map stays |
| ![Original](ai-speed-original.jpg) | ![Normal](ai-speed-off.jpg) | ![AI Masking](ai-speed-on.jpg) |
| a number that changes | the last digit is a smudge | every digit is clean |
| ![Original](ai-scope-original.jpg) | ![Normal](ai-scope-off.jpg) | ![AI Masking](ai-scope-on.jpg) |
| a red dot sight in front of an explosion | the sight fades | the sight stays |

**When to use it**

- Parts of your UI get blurred with the normal protection: try it, and compare a few seconds of both
  ([Cut](#cut) is handy for that).
- Your UI already looks fine: leave it off. It takes about twice as long and changes little.

**How good is it?** On 12 test clips it had not learned from, it found about 90% of the UI, and about 7% of what it
marked was not UI. It is a little better in games it has learned from than in new ones. So now and then it
misses something, or keeps a piece of the game sharp that should be blurred. What is behind a see-through
panel stays sharp as well.

**Good to know**

- It runs on your graphics card and is part of the program (6 MB). Nothing is downloaded or uploaded.
- It needs "Keep HUD and overlays sharp" to be on. The sensitivity above has no effect on it.
- It works together with Speed, Balanced, Quality and [RIFE](#rife).

## RIFE

[RIFE](https://github.com/hzwer/Practical-RIFE) is a neural network that draws the picture between two
frames. It is part of the program (version 4.6, 10 MB), so there is nothing to download. It can do two things:

**Repair difficult spots** is the same as [Quality](#speed-balanced-quality): your clip keeps its frame rate,
and RIFE helps where the motion is too fast to follow.

**Double the frame rate** makes a new frame between every two of yours: 60 fps become 120, 30 become 60.
Then all of them are blurred, so the result is really smooth on a 120 Hz screen.

| Your frame | The next one, drawn by RIFE | What the game really showed there |
| --- | --- | --- |
| ![Your frame](rife-before.jpg) | ![Drawn by RIFE](rife-made.jpg) | ![The real frame](rife-real.jpg) |

For this test every second frame of a real 120 fps recording was thrown away, and RIFE had to draw it again.

- It takes about 2.5 times as long as your clip plays (1440p with 60 fps on an RTX 4070 SUPER), and the file
  gets bigger.
- The text and lines of your HUD are kept exactly as they are in your recording.
- Very fast things that are only in one of the two frames, like a hand swinging past, can look see-through
  in the new frame. At 120 fps that is hard to notice.
- A clip that already has 120 fps stays as it is. With "60 fps" chosen, only 30 fps clips are doubled.

## Frame rate

On the Encoder tab. **Source** keeps the frame rate of each clip.

- **60 fps** and **30 fps** lower the rate of faster clips, for example 120 to 60. Each new frame gets the
  motion of all the frames it stands for.
- **120 fps** can only be chosen if it does something: when a clip has more than 120 fps, or when
  [RIFE](#rife) doubles the frame rate.

## Soften unreliable motion

Sometimes a detail seems to stand still although everything around it moves, such as thin fences,
sparks or a crosshair. With this on, such spots are blurred less instead of being smeared in the
wrong direction. Leave it on unless you see small sharp dots in the blur.

| Original | Off | On |
| --- | --- | --- |
| ![Original](guard-original.jpg) | ![Off](guard-off.jpg) | ![On](guard-on.jpg) |
| a health bar, enlarged | the bar gets dirty | the bar stays clean |

## Blend in linear light

Mixes the pictures the way light adds up in reality. Bright spots keep their strength and leave
brighter trails, best seen on lamps, the sun on water or muzzle flashes.

| Original | Off | On |
| --- | --- | --- |
| ![Original](linear-original.jpg) | ![Off](linear-off.jpg) | ![On](linear-on.jpg) |

## Dither samples

Shifts the samples a little from pixel to pixel, which turns visible steps in long trails into fine
grain that is much harder to notice. Shown with only 16 samples:

| Off | On |
| --- | --- |
| ![Off](samples-16.jpg) | ![On](dither.jpg) |

## Motion search

"Quality" on the Flow tab: how thoroughly the graphics card looks for where every part of the picture
went. Only very fast motion shows a difference.

| Fast | Medium (Flow blur) | Slow |
| --- | --- | --- |
| ![Fast](motion-fast.jpg) | ![Medium](motion-medium.jpg) | ![Slow](motion-slow.jpg) |

Flow blur checks and corrects the result itself, so Slow is rarely better than Medium.

## Motion grid

How fine the blocks are for which the motion is measured. Measured against real high-speed recordings,
1 and 2 are not better than 4 for Flow blur, only slower.

| 1 | 2 | 4 |
| --- | --- | --- |
| ![1](grid-1.jpg) | ![2](grid-2.jpg) | ![4](grid-4.jpg) |

## Cut

Renders only a part of a clip. Press **Cut** under the clip's name, or right-click it in the list:

![The cutter: a timeline with two handles](cut.jpg)

- **First** and **Last**: only that many seconds, such as the last 30 of a 3 minute recording.
- **From - to**: drag the two ends, or type the times.
- **Use for all clips** gives every clip in the list the same part.

The picture shows the frame at the end you are dragging. The recording itself is never cut.

## File quality

"Quality" on the Encoder tab (QP). Lower numbers keep more detail and make bigger files. The same
piece of grass, enlarged. The largest of these files is 11 times the size of the smallest:

| **1/6**: 18 (largest file) | **2/6**: 22 | **3/6**: 28 (normal) |
| --- | --- | --- |
| ![18 (largest file)](file-quality-18.jpg) | ![22](file-quality-22.jpg) | ![28 (normal)](file-quality-28.jpg) |
| **4/6**: 32 | **5/6**: 36 | **6/6**: 40 (smallest file) |
| ![32](file-quality-32.jpg) | ![36](file-quality-36.jpg) | ![40 (smallest file)](file-quality-40.jpg) |

## Audio

**Merge all audio tracks into one**, on the Encoder tab. For recordings with the game on one track and your
voice on another: most players, Discord and upload sites only play the first track, so your voice is missing
there. With this on, the new clip has one track with everything, each part as loud as before.

- Off (normal): every track is kept, so you can still edit them one by one.
- Leave it off if your first track already has everything, like some recording setups do. You would hear your
  voice twice.
- Clips with only one track stay as they are.

## Samples (Classic engine)

The Classic engine invents this many in-between frames and mixes them. More make smoother trails,
and the render time grows with the number.

| **1/6**: 2x | **2/6**: 3x | **3/6**: 4x |
| --- | --- | --- |
| ![2x](classic-2.jpg) | ![3x](classic-3.jpg) | ![4x](classic-4.jpg) |
| **4/6**: 6x | **5/6**: 8x | **6/6**: 16x |
| ![6x](classic-6.jpg) | ![8x](classic-8.jpg) | ![16x](classic-16.jpg) |

## Weighting (Classic engine)

| Linear | Hermite |
| --- | --- |
| ![Linear](classic-4.jpg) | ![Hermite](classic-hermite.jpg) |
| more blur | lighter, more weight on the frame itself |
