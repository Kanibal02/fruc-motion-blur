# FRUC Motion Blur

**Adds real-looking motion blur to your game clips, after you recorded them.** Drop the clips in, pick a
look, press Render. Your health bar, crosshair and chat stay sharp.

![The program with a few clips in the list](docs/images/app.png)

> [!IMPORTANT]
> You need an **NVIDIA RTX 30 series card or newer** (30, 40, 50) and Windows 10 or 11. Older NVIDIA cards,
> AMD and Intel don't have the motion hardware it works with. The program tells you if your card can't do it.

## What it looks like

| Your recording | Short | Long |
| --- | --- | --- |
| ![No blur](fruc-motion-blur-rs/docs/options/original.jpg) | ![Short blur](fruc-motion-blur-rs/docs/options/blur-amount-100.jpg) | ![Long blur](fruc-motion-blur-rs/docs/options/blur-amount-200.jpg) |
| every frame is frozen | clear, natural blur | strong, extra smooth |

The game's own UI doesn't get smeared along with the world:

| Your recording | Without protection | With it (always on by default) |
| --- | --- | --- |
| ![Original HUD](fruc-motion-blur-rs/docs/options/hud-original.jpg) | ![Smeared HUD](fruc-motion-blur-rs/docs/options/hud-off.jpg) | ![Sharp HUD](fruc-motion-blur-rs/docs/options/hud-on.jpg) |

## Get it

1. Download the newest `FRUC-Motion-Blur-Setup` from the [releases page](https://github.com/Kanibal02/fruc-motion-blur/releases/latest).
2. Run it. It installs for your account only and doesn't ask for admin rights.

Windows may say "Windows protected your PC", because the installer isn't signed. Click **More info**, then
**Run anyway**. Everything it needs is inside, FFmpeg too.

## How to use it

1. **Drop clips** or whole folders on the window. Or right-click a video: **Send to**, **FRUC Motion Blur**.
2. Pick **Short** or **Long**. If you're not sure: Short.
3. Press **Render**.

The blurred clip appears next to the original, with `_flowblur_` in its name. **Your original is never
changed.**

| Setting | When to use it |
| --- | --- |
| **Speed** | long clips, or when you're in a hurry |
| **Balanced** | almost always. A 1440p clip with 60 fps takes about as long as it plays on an RTX 4070 SUPER |
| **Quality** | the final version of an edit. Takes 3 to 5 times as long, with the fewest artifacts |

Every other option is explained with photos in **[What the options do](fruc-motion-blur-rs/docs/options/README.md)**.

### Only blur the part you need

Press **Cut** (or right-click a clip) to render only the first or last seconds, or something like 0:31 to
0:52. The original stays whole.

![Choosing a part of a clip on its timeline](docs/images/cut.png)

## What it can do

- **Flow blur**, our own engine: it measures how every part of the picture moves and blurs it along exactly
  that way, on the graphics card.
- **HUD protection** finds everything that stands still on the screen and keeps it sharp.
- **AI Masking** (experimental): a small neural network that looks for the game's UI instead. Slower, but it
  also finds menus that open, maps and changing numbers. [Photos](fruc-motion-blur-rs/docs/options/README.md#ai-masking)
- **60 to 120 fps** with RIFE, a neural network that draws the missing frames.
  [Photos](fruc-motion-blur-rs/docs/options/README.md#rife)
- **Classic**, the engine of the first version, is still there.
- Keeps every audio track, or merges them into one so your voice is heard everywhere.
  [When to use it](fruc-motion-blur-rs/docs/options/README.md#audio)
- Many clips in one go, with H.264, H.265 or AV1 files as the result.
- Takes MP4, MKV, MOV, WebM, AVI and more, upright phone videos too. HDR clips come out as normal SDR.
- Looks for updates by itself and installs them when you say so.

## Questions

<details>
<summary><b>Is anything uploaded?</b></summary>

No. Everything happens on your PC. The program only asks GitHub whether there's a new version, and you can
turn that off.
</details>

<details>
<summary><b>Which recording settings are best?</b></summary>

60 fps or more, and turn off the game's own motion blur, or you get both. More frames per second make the
blur more accurate.
</details>

<details>
<summary><b>The file is too big, or looks blocky</b></summary>

Change **Quality** on the Encoder tab. Lower numbers look better and make bigger files; 28 is normal.
[See the difference](fruc-motion-blur-rs/docs/options/README.md#file-quality).
</details>

<details>
<summary><b>A part of my UI gets blurred</b></summary>

Open **Advanced** and raise **Sensitivity**, or try **AI Masking**.
</details>

<details>
<summary><b>It says my graphics card can't be used</b></summary>

If it's an RTX 30 card or newer, install the newest NVIDIA driver and restart the PC. On a laptop, check that
the NVIDIA card is turned on. Other cards can't run it.
</details>

## For developers

The program is written in Rust. How to build it, the command line tool and the tests:
[fruc-motion-blur-rs](fruc-motion-blur-rs/README.md).

## Credits and licence

MIT, see [LICENSE](LICENSE). Quality mode uses [RIFE](https://github.com/hzwer/Practical-RIFE) (MIT) for
the pictures between frames. Reading and writing videos is done by [FFmpeg](https://ffmpeg.org), which is
included under the GPL v3.
