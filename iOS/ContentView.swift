import SwiftUI

struct ContentView: View {
    @StateObject private var viewModel = BrewDetectionViewModel()
    
    var body: some View {
        ZStack {
            // Camera preview - always show it
            CameraPreviewView(camera: viewModel.camera)
                .ignoresSafeArea()
            
            // Overlay UI
            VStack {
                // Top bar with status
                TopStatusBar(
                    isModelLoaded: viewModel.classifier.isModelLoaded,
                    isMonitoring: viewModel.state == .monitoring
                )
                
                Spacer()
                
                // Prediction display
                if let prediction = viewModel.currentPrediction {
                    PredictionCard(prediction: prediction)
                        .padding(.horizontal)
                    
                    ProbabilityBarsView(probabilities: prediction.allProbabilities)
                        .frame(height: 200)
                        .padding(.horizontal)
                }
                
                // Controls
                ControlsView(
                    state: viewModel.state,
                    onStart: { viewModel.startMonitoring() },
                    onStop: { viewModel.stopMonitoring() }
                )
                .padding()
                .padding(.bottom, 20)
            }
            
            // Perfect detection overlay
            if viewModel.state == .perfectDetected {
                PerfectDetectionOverlay(onDismiss: { viewModel.resetAfterDetection() })
            }
        }
        .preferredColorScheme(.dark)
        .onAppear {
            // Auto-start monitoring when app opens
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                viewModel.startMonitoring()
            }
        }
    }
}

// MARK: - Top Status Bar

struct TopStatusBar: View {
    let isModelLoaded: Bool
    let isMonitoring: Bool
    
    var body: some View {
        HStack {
            // Model status
            HStack(spacing: 6) {
                Circle()
                    .fill(isModelLoaded ? Color.green : Color.orange)
                    .frame(width: 8, height: 8)
                Text(isModelLoaded ? "Model Ready" : "Loading...")
                    .font(.caption)
            }
            
            Spacer()
            
            // Monitoring status
            if isMonitoring {
                HStack(spacing: 6) {
                    Circle()
                        .fill(Color.red)
                        .frame(width: 8, height: 8)
                    Text("LIVE")
                        .font(.caption.bold())
                        .foregroundColor(.red)
                }
            }
        }
        .padding()
        .background(.ultraThinMaterial)
    }
}

// MARK: - Prediction Card

struct PredictionCard: View {
    let prediction: ChaiMLClassifier.BrewPrediction
    
    var stageColor: Color {
        switch prediction.topClass {
        case "water_raw": return .blue
        case "tea_leaves_added": return .brown.opacity(0.6)
        case "early_boil": return .brown
        case "milk_added": return .white
        case "light_brew": return .orange.opacity(0.7)
        case "perfect": return .green
        case "over_brewed": return .red
        default: return .gray
        }
    }
    
    var body: some View {
        HStack {
            // Color indicator
            Circle()
                .fill(stageColor)
                .frame(width: 40, height: 40)
            
            VStack(alignment: .leading, spacing: 4) {
                Text(prediction.displayName)
                    .font(.title2.bold())
                    .foregroundColor(.white)
                
                Text(String(format: "%.1f%% confidence", prediction.confidence * 100))
                    .font(.subheadline)
                    .foregroundColor(.white.opacity(0.8))
            }
            
            Spacer()
            
            // Inference time
            Text(String(format: "%.0fms", prediction.inferenceTimeMs))
                .font(.caption.monospaced())
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(Color.black.opacity(0.5))
                .cornerRadius(4)
                .foregroundColor(.white)
        }
        .padding()
        .background(.ultraThinMaterial)
        .cornerRadius(12)
    }
}

// MARK: - Probability Bars

struct ProbabilityBarsView: View {
    let probabilities: [String: Float]
    
    private let stageOrder = ["water_raw", "tea_leaves_added", "early_boil",
                               "milk_added", "light_brew", "perfect", "over_brewed"]
    
    private let stageColors: [String: Color] = [
        "water_raw": .blue,
        "tea_leaves_added": .brown.opacity(0.6),
        "early_boil": .brown,
        "milk_added": .white,
        "light_brew": .orange.opacity(0.7),
        "perfect": .green,
        "over_brewed": .red
    ]
    
    var body: some View {
        VStack(spacing: 8) {
            ForEach(stageOrder, id: \.self) { stage in
                HStack(spacing: 8) {
                    Text(stage.replacingOccurrences(of: "_", with: " "))
                        .font(.caption)
                        .frame(width: 90, alignment: .trailing)
                        .foregroundColor(.white)
                    
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            Rectangle()
                                .fill(Color.white.opacity(0.2))
                            
                            Rectangle()
                                .fill(stageColors[stage] ?? .gray)
                                .frame(width: geo.size.width * CGFloat(probabilities[stage] ?? 0))
                        }
                        .cornerRadius(3)
                    }
                    
                    Text(String(format: "%.0f%%", (probabilities[stage] ?? 0) * 100))
                        .font(.caption.monospaced())
                        .frame(width: 40, alignment: .trailing)
                        .foregroundColor(.white)
                }
                .frame(height: 20)
            }
        }
        .padding()
        .background(.ultraThinMaterial)
        .cornerRadius(12)
    }
}

// MARK: - Controls

struct ControlsView: View {
    let state: BrewDetectionViewModel.DetectionState
    let onStart: () -> Void
    let onStop: () -> Void
    
    var body: some View {
        HStack(spacing: 20) {
            if state == .monitoring {
                Button(action: onStop) {
                    HStack {
                        Image(systemName: "stop.fill")
                        Text("Stop")
                    }
                    .font(.headline)
                    .foregroundColor(.white)
                    .frame(maxWidth: .infinity)
                    .padding()
                    .background(Color.red)
                    .cornerRadius(12)
                }
            } else {
                Button(action: onStart) {
                    HStack {
                        Image(systemName: "play.fill")
                        Text("Start Monitoring")
                    }
                    .font(.headline)
                    .foregroundColor(.white)
                    .frame(maxWidth: .infinity)
                    .padding()
                    .background(Color.orange)
                    .cornerRadius(12)
                }
            }
        }
    }
}

// MARK: - Perfect Detection Overlay

struct PerfectDetectionOverlay: View {
    let onDismiss: () -> Void
    
    var body: some View {
        ZStack {
            Color.black.opacity(0.7)
                .ignoresSafeArea()
            
            VStack(spacing: 24) {
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 80))
                    .foregroundColor(.green)
                
                Text("Perfect Chai!")
                    .font(.largeTitle.bold())
                    .foregroundColor(.white)
                
                Text("Your chai has reached the ideal brew stage")
                    .font(.body)
                    .foregroundColor(.white.opacity(0.8))
                    .multilineTextAlignment(.center)
                
                Button(action: onDismiss) {
                    Text("Done")
                        .font(.headline)
                        .foregroundColor(.black)
                        .frame(width: 200)
                        .padding()
                        .background(Color.white)
                        .cornerRadius(12)
                }
                .padding(.top, 20)
            }
            .padding(40)
        }
    }
}

// MARK: - Camera Permission View

struct CameraPermissionView: View {
    var body: some View {
        VStack(spacing: 20) {
            Image(systemName: "camera.fill")
                .font(.system(size: 60))
                .foregroundColor(.gray)
            
            Text("Camera Access Required")
                .font(.title2.bold())
            
            Text("ChaiVision needs camera access to detect your chai brew stage")
                .font(.body)
                .foregroundColor(.secondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 40)
            
            Button("Open Settings") {
                if let url = URL(string: UIApplication.openSettingsURLString) {
                    UIApplication.shared.open(url)
                }
            }
            .padding()
            .background(Color.orange)
            .foregroundColor(.white)
            .cornerRadius(10)
        }
    }
}

#Preview {
    ContentView()
}
