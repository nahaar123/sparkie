# sparkie: attendance marking with face detection

Experiments in recognising faces for attendance, using OpenCV Haar cascades for detection and the
LBPH recogniser for identification.

## Contents
| File | Purpose |
|---|---|
| `training.py` | `FaceRecognizer` class to train, save and test a model |
| `face_recognition_script.py` | Earlier function-based version of the same |
| `prediction.py` | Labels the faces in a test image |

## Current status: does not run yet
- `training.py` has a syntax error (indentation, line 95).
- `face_recognition_script.py` has a syntax error (incomplete accuracy line, line 61).
- `prediction.py` imports a `facedetection` module that is not in this repository, and a `training`
  function that `training.py` does not define.

## Setup (once the code is fixed)
```bash
pip install -r requirements.txt
```
Also needed:
- `haarcascade_frontalface_default.xml`, from the
  [OpenCV repository](https://github.com/opencv/opencv/tree/4.x/data/haarcascades)
- `Dataset/` and `TestDataset/` folders with images named like `User.1.1.jpg`, where the first number is
  the person's ID

## Privacy
Face images are personal data. Get each person's consent and do not commit their images.

## License
[MIT](LICENSE)
