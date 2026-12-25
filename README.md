# sparkie: attendance marking with face detection

Experiments in recognising faces for attendance, using OpenCV Haar cascades for detection and the
LBPH recogniser for identification.

## Contents
| File | Purpose |
|---|---|
| `training.py` | `FaceRecognizer` class to train, save and test a model |
| `face_recognition_script.py` | Earlier function-based version of the same |
| `prediction.py` | Labels the faces in a test image |
| `facedetection.py` | Finds and crops faces for `prediction.py` |

## Setup
```bash
pip install -r requirements.txt
```

## Data
Name images like `User.1.1.jpg`, where the first number is the person's ID and the second is the image number.

| Script | Training images | Test images |
|---|---|---|
| `training.py` | `Dataset/` | `TestDataset/` |
| `face_recognition_script.py` | `Dataset/` | `TestDataset/` |
| `prediction.py` | `training-data/` | `test-data/1.jpeg` |

Edit the `names` dictionary in `prediction.py` to match your IDs.

## Run
```bash
python training.py      # train, save Dataset/training.xml and report accuracy
python prediction.py    # show the test image with names on detected faces
```

## Limits
It recognises faces but does not yet record attendance. A face of someone not in the training data is
still given the closest name, because `prediction.py` applies no confidence threshold.

## Privacy
Face images are personal data. Get each person's consent and do not commit their images.

## License
[MIT](LICENSE)
