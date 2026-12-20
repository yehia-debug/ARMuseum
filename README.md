# AR Exhibit Guide

A marker-based augmented reality guide for museums and campus exhibits. Point a camera at a printed ArUco marker and an information card appears over the live view, anchored to the marker. Each marker ID maps to one exhibit in a JSON file, so adding an exhibit means adding an entry. It runs locally with OpenCV and needs no AR framework or neural network.

## Demo

![Info card anchored to a marker](docs/demo.gif)

## Quick start

1. Install [Python 3.10 or newer](https://www.python.org/downloads/).
   On Windows, tick **Add python.exe to PATH** in the installer.
2. On this GitHub page, click **Code** > **Download ZIP**, then unzip it.
3. Print `data/raw/marker_1.png` with the black square at **10 cm** (the app assumes that size). Marker 0 at `data/raw/marker_0.png` is a test marker.
4. Put your images or videos in `data/raw`, for example a phone video of the printed marker.
5. Start it:
   - **Windows:** double-click `run.bat`. To process one file, drag it onto `run.bat`.
     If Windows shows "Windows protected your PC", click **More info** > **Run anyway**.
   - **Mac / Linux:** run `sh run.sh` in a terminal in this folder (add a file path to process one file).

The first start downloads the requirements and takes a few minutes. Results are saved to `data/output`.

## Limitations and challenges

**Limitations**
- Live webcam mode is untested. No webcam was found on the test PC, so only recorded video has been run. Not solved.
- When the marker sits near the edge of the frame, some pose axes go off-screen and may be unreliable. Not solved.

**Challenges**
- We wanted accurate card placement, but no camera calibration file is included, so the app uses approximate camera settings. The card's size and perspective can be off. We worked around it by using approximate intrinsics; a checkerboard calibration would fix it.

## License

[MIT](LICENSE)
