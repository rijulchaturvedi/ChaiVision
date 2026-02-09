# ChaiVision 🍵

An iOS app that uses machine learning to detect when your chai has reached the perfect brew stage. Point your camera at the pot, and the app alerts you when it's ready.

![Swift](https://img.shields.io/badge/Swift-5.9-orange)
![iOS](https://img.shields.io/badge/iOS-16.0+-blue)
![CoreML](https://img.shields.io/badge/CoreML-MobileNetV2-green)
![Python](https://img.shields.io/badge/Python-3.9+-yellow)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)

## Demo

<p align="center">
  <img src="screenshots/app_demo.png" width="300" alt="ChaiVision Demo">
</p>

## Features

- **Real-time ML inference** at ~7ms per frame on iPhone
- **7 brew stage detection**: water_raw, tea_leaves_added, early_boil, milk_added, light_brew, perfect, over_brewed
- **Automatic alerts** with haptic feedback when perfect brew is detected
- **Live probability bars** showing confidence across all classes
- **Auto-start monitoring** on app launch

## How It Works

1. **Data Collection**: Extracted frames from chai-making videos
2. **Labeling**: Manually classified ~110 images into 7 brew stages
3. **Training**: Fine-tuned MobileNetV2 using transfer learning (PyTorch)
4. **Export**: Converted to CoreML for on-device inference
5. **iOS App**: Built with SwiftUI + AVFoundation + Vision framework

## Model Performance

| Metric | Value |
|--------|-------|
| Validation Accuracy | 86.4% |
| Inference Time | ~7ms |
| Model Size | ~14MB |
| Training Images | 111 |

## Project Structure

```
ChaiVision/
├── iOS/                              # iOS App Source Code
│   ├── ChaiVisionApp.swift           # App entry point
│   ├── ContentView.swift             # Main UI with all views
│   ├── CameraManager.swift           # AVFoundation camera handling
│   ├── ChaiMLClassifier.swift        # CoreML + Vision wrapper
│   ├── BrewDetectionViewModel.swift  # App state management
│   └── CameraPreviewView.swift       # Camera preview layer
│
├── Training/                         # ML Training Pipeline
│   ├── chai_training_notebook.py     # PyTorch training script
│   └── requirements.txt              # Python dependencies
│
├── screenshots/                      # App screenshots
├── .gitignore
├── LICENSE
└── README.md
```

## Requirements

### iOS App
- iOS 16.0+
- iPhone with camera
- Xcode 15+

### Training
- Python 3.9+
- PyTorch 2.0+
- macOS (for CoreML export)

## Installation

### Running the iOS App

1. Clone the repo
   ```bash
   git clone https://github.com/yourusername/ChaiVision.git
   cd ChaiVision
   ```

2. Open Xcode and create a new iOS App project named "ChaiVision"

3. Copy all files from the `iOS/` folder into your Xcode project

4. Add your trained `ChaiClassifier.mlpackage` to the project (or train your own, see below)

5. Add Camera permission to Info.plist:
   - Key: `Privacy - Camera Usage Description`
   - Value: `ChaiVision needs camera access to detect your chai brew stage`

6. Select your development team in Signing & Capabilities

7. Build and run on your iPhone (simulator won't work - needs camera)

### Training Your Own Model

1. Collect images of chai at various brew stages

2. Organize into folders by class name:
   ```
   data/
   ├── water_raw/
   ├── tea_leaves_added/
   ├── early_boil/
   ├── milk_added/
   ├── light_brew/
   ├── perfect/
   └── over_brewed/
   ```

3. Install dependencies:
   ```bash
   cd Training
   pip install -r requirements.txt
   ```

4. Update `DATA_DIR` in `chai_training_notebook.py` to point to your data folder

5. Run the training script:
   ```bash
   python chai_training_notebook.py
   ```

6. The script outputs:
   - `models/chai_model_best.pth` - PyTorch checkpoint
   - `models/ChaiClassifier.mlpackage` - CoreML model for iOS

7. Drag `ChaiClassifier.mlpackage` into your Xcode project

## Tech Stack

### iOS App
- Swift 5.9
- SwiftUI
- AVFoundation (camera capture)
- Vision (ML inference)
- CoreML (model runtime)

### ML Training
- Python 3.9+
- PyTorch / torchvision
- MobileNetV2 (transfer learning from ImageNet)
- coremltools (CoreML export)

## Key ML Concepts Demonstrated

- **Transfer Learning**: Fine-tuned MobileNetV2 pretrained on ImageNet
- **Class Imbalance Handling**: Weighted loss function for underrepresented classes
- **Data Augmentation**: Random crops, flips, color jitter, rotation
- **Early Stopping**: Prevent overfitting with patience-based stopping
- **On-Device Inference**: CoreML for real-time mobile ML

## Lessons Learned

- **Transfer learning works with small datasets**: 111 images was enough for a working POC
- **Class imbalance matters**: Classes with few samples (over_brewed: 1 image) perform poorly
- **Data collection is the real work**: Labeling and organizing data took longer than writing code
- **CoreML is fast**: 7ms inference on-device with no optimization needed

## Future Improvements

- [ ] Collect more training data, especially for underrepresented classes
- [ ] Add brew timer prediction ("30 seconds to perfect")
- [ ] Support different lighting conditions via white balance calibration
- [ ] Add sound alerts for background monitoring
- [ ] Apple Watch companion app

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Author

**Rijul Chaturvedi**
- GitHub: [@yourusername](https://github.com/rijulchaturvedi)
- LinkedIn: [Rijul Chaturvedi](https://www.linkedin.com/in/rijul-chaturvedi/)

## Acknowledgments

- MobileNetV2 pretrained weights from PyTorch/torchvision
- Built with guidance from Claude (Anthropic)
