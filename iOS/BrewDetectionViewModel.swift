import SwiftUI
import Combine
import UserNotifications

class BrewDetectionViewModel: ObservableObject {
    enum DetectionState {
        case idle
        case monitoring
        case perfectDetected
    }
    
    @Published var state: DetectionState = .idle
    @Published var currentPrediction: ChaiMLClassifier.BrewPrediction?
    @Published var confidenceThreshold: Float = 0.70
    
    let camera = CameraManager()
    let classifier = ChaiMLClassifier()
    
    private var cancellables = Set<AnyCancellable>()
    private var consecutivePerfectFrames = 0
    private let requiredConsecutiveFrames = 3
    
    init() {
        setupBindings()
        requestNotificationPermission()
    }
    
    private func setupBindings() {
        // When camera produces a frame and we're monitoring, run classification
        camera.$currentFrame
            .compactMap { $0 }
            .filter { [weak self] _ in self?.state == .monitoring }
            .sink { [weak self] pixelBuffer in
                self?.classifier.classify(pixelBuffer: pixelBuffer)
            }
            .store(in: &cancellables)
        
        // When classifier produces prediction, update state
        classifier.$lastPrediction
            .compactMap { $0 }
            .sink { [weak self] prediction in
                self?.handlePrediction(prediction)
            }
            .store(in: &cancellables)
    }
    
    private func handlePrediction(_ prediction: ChaiMLClassifier.BrewPrediction) {
        currentPrediction = prediction
        
        if prediction.topClass == "perfect" && prediction.confidence >= confidenceThreshold {
            consecutivePerfectFrames += 1
            
            if consecutivePerfectFrames >= requiredConsecutiveFrames {
                triggerPerfectDetection()
            }
        } else {
            consecutivePerfectFrames = 0
        }
    }
    
    private func triggerPerfectDetection() {
        guard state == .monitoring else { return }
        
        state = .perfectDetected
        
        // Haptic feedback
        let generator = UINotificationFeedbackGenerator()
        generator.notificationOccurred(.success)
        
        // Stop monitoring
        stopMonitoring()
        
        // Notification
        scheduleLocalNotification()
    }
    
    func startMonitoring() {
        consecutivePerfectFrames = 0
        state = .monitoring
        camera.start()
        
        // Light haptic to confirm start
        let generator = UIImpactFeedbackGenerator(style: .light)
        generator.impactOccurred()
    }
    
    func stopMonitoring() {
        state = .idle
        camera.stop()
    }
    
    func resetAfterDetection() {
        state = .idle
        consecutivePerfectFrames = 0
    }
    
    private func requestNotificationPermission() {
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
    }
    
    private func scheduleLocalNotification() {
        let content = UNMutableNotificationContent()
        content.title = "Chai Ready! ☕"
        content.body = "Your chai has reached the perfect brew."
        content.sound = .default
        
        let trigger = UNTimeIntervalNotificationTrigger(timeInterval: 0.1, repeats: false)
        let request = UNNotificationRequest(identifier: "perfect-brew", content: content, trigger: trigger)
        
        UNUserNotificationCenter.current().add(request)
    }
}
