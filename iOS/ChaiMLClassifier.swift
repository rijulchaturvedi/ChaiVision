import CoreML
import Vision
import SwiftUI
import Combine

class ChaiMLClassifier: ObservableObject {
    private var visionModel: VNCoreMLModel?
    private var classificationRequest: VNCoreMLRequest?
    
    @Published var isModelLoaded = false
    @Published var lastPrediction: BrewPrediction?
    
    struct BrewPrediction: Equatable {
        let topClass: String
        let confidence: Float
        let allProbabilities: [String: Float]
        let inferenceTimeMs: Double
        
        var displayName: String {
            topClass.replacingOccurrences(of: "_", with: " ").capitalized
        }
    }
    
    init() {
        loadModel()
    }
    
    private func loadModel() {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                let config = MLModelConfiguration()
                config.computeUnits = .all
                
                let mlModel = try ChaiClassifier(configuration: config).model
                let visionModel = try VNCoreMLModel(for: mlModel)
                
                DispatchQueue.main.async {
                    self?.visionModel = visionModel
                    self?.setupRequest()
                    self?.isModelLoaded = true
                }
            } catch {
                print("Failed to load model: \(error)")
            }
        }
    }
    
    private func setupRequest() {
        guard let visionModel = visionModel else { return }
        
        classificationRequest = VNCoreMLRequest(model: visionModel) { [weak self] request, error in
            self?.processResults(request: request, error: error)
        }
        
        classificationRequest?.imageCropAndScaleOption = .centerCrop
    }
    
    private var inferenceStartTime: CFAbsoluteTime = 0
    
    private func processResults(request: VNRequest, error: Error?) {
        let inferenceTime = (CFAbsoluteTimeGetCurrent() - inferenceStartTime) * 1000
        
        guard let results = request.results as? [VNClassificationObservation] else { return }
        
        var probabilities: [String: Float] = [:]
        for observation in results {
            probabilities[observation.identifier] = observation.confidence
        }
        
        guard let top = results.first else { return }
        
        let prediction = BrewPrediction(
            topClass: top.identifier,
            confidence: top.confidence,
            allProbabilities: probabilities,
            inferenceTimeMs: inferenceTime
        )
        
        DispatchQueue.main.async {
            self.lastPrediction = prediction
        }
    }
    
    func classify(pixelBuffer: CVPixelBuffer) {
        guard let request = classificationRequest else { return }
        
        inferenceStartTime = CFAbsoluteTimeGetCurrent()
        
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        
        DispatchQueue.global(qos: .userInteractive).async {
            do {
                try handler.perform([request])
            } catch {
                print("Classification failed: \(error)")
            }
        }
    }
}
