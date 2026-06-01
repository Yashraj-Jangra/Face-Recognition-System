import Foundation
import TensorFlowLite
import React

/**
 * FaceRecognitionModule.swift
 * ===========================
 * iOS native module wrapping YuNet + MobileFaceNet INT8 via TensorFlow Lite Swift.
 *
 * Exposed to React Native:
 *   initialize()        → loads both TFLite models into memory
 *   detectFace(base64)  → returns faces array with bounding boxes + landmarks
 *   getEmbedding(base64)→ returns 128-d normalised embedding array
 *   release()           → frees interpreters
 */
@objc(FaceRecognitionModule)
class FaceRecognitionModule: NSObject {

    // MARK: - State
    private var yunetInterpreter: Interpreter?
    private var mbfInterpreter: Interpreter?
    private var isInitialized = false

    // MARK: - Constants
    private let yunetW = 160, yunetH = 120
    private let mbfSize = 112
    private let embeddingDim = 512
    private let confidenceThreshold: Float = 0.6

    // MARK: - Initialize
    @objc func initialize(_ resolve: @escaping RCTPromiseResolveBlock,
                           rejecter reject: @escaping RCTPromiseRejectBlock) {
        guard !isInitialized else { resolve(true); return }

        do {
            var options = Interpreter.Options()
            options.threadCount = 2

            // Try Metal GPU delegate on iOS
            var delegates: [Delegate] = []
            if let metalDelegate = MetalDelegate() {
                delegates.append(metalDelegate)
            }

            yunetInterpreter = try Interpreter(
                modelPath: modelPath("yunet"),
                options: options,
                delegates: delegates
            )
            mbfInterpreter = try Interpreter(
                modelPath: modelPath("mobilefacenet_int8"),
                options: options,
                delegates: delegates
            )

            try yunetInterpreter?.allocateTensors()
            try mbfInterpreter?.allocateTensors()

            isInitialized = true
            resolve(true)
        } catch {
            reject("INIT_ERROR", "Failed to load TFLite models: \(error)", error)
        }
    }

    // MARK: - Face Detection
    @objc func detectFace(_ base64Frame: String,
                           resolver resolve: @escaping RCTPromiseResolveBlock,
                           rejecter reject: @escaping RCTPromiseRejectBlock) {
        guard isInitialized, let interpreter = yunetInterpreter else {
            reject("NOT_INITIALIZED", "Call initialize() first", nil); return
        }
        guard let imageData = Data(base64Encoded: base64Frame),
              let uiImage = UIImage(data: imageData),
              let cgImage = uiImage.cgImage else {
            reject("DECODE_ERROR", "Failed to decode image", nil); return
        }

        do {
            let inputData = try imageToInputData(cgImage,
                                                 width: yunetW,
                                                 height: yunetH,
                                                 normalize: true)
            try interpreter.copy(inputData, toInputAt: 0)
            try interpreter.invoke()

            let outputTensor = try interpreter.output(at: 0)
            let results = parseFaces(
                outputTensor: outputTensor,
                origW: Float(cgImage.width),
                origH: Float(cgImage.height)
            )
            resolve(results)
        } catch {
            reject("DETECT_ERROR", "Detection failed: \(error)", error)
        }
    }

    // MARK: - Embedding
    @objc func getEmbedding(_ base64Crop: String,
                             resolver resolve: @escaping RCTPromiseResolveBlock,
                             rejecter reject: @escaping RCTPromiseRejectBlock) {
        guard isInitialized, let interpreter = mbfInterpreter else {
            reject("NOT_INITIALIZED", "Call initialize() first", nil); return
        }
        guard let imageData = Data(base64Encoded: base64Crop),
              let uiImage = UIImage(data: imageData),
              let cgImage = uiImage.cgImage else {
            reject("DECODE_ERROR", "Failed to decode face crop", nil); return
        }

        do {
            let inputData = try imageToInputData(cgImage,
                                                 width: mbfSize,
                                                 height: mbfSize,
                                                 normalize: true)
            try interpreter.copy(inputData, toInputAt: 0)
            try interpreter.invoke()

            let outputTensor = try interpreter.output(at: 0)
            var embedding = outputTensor.data.withUnsafeBytes {
                Array(UnsafeBufferPointer<Float32>(
                    start: $0.baseAddress!.assumingMemoryBound(to: Float32.self),
                    count: embeddingDim
                ))
            }

            // L2 normalise
            let norm = sqrt(embedding.map { $0 * $0 }.reduce(0, +))
            if norm > 0 { embedding = embedding.map { $0 / norm } }

            resolve(embedding.map { Double($0) })
        } catch {
            reject("EMBED_ERROR", "Embedding failed: \(error)", error)
        }
    }

    // MARK: - Helpers
    private func modelPath(_ name: String) -> String {
        guard let path = Bundle.main.path(forResource: name, ofType: "tflite") else {
            fatalError("Model \(name).tflite not found in bundle")
        }
        return path
    }

    private func imageToInputData(_ cgImage: CGImage,
                                   width: Int,
                                   height: Int,
                                   normalize: Bool) throws -> Data {
        let bytesPerPixel = 4
        let bitmapData = UnsafeMutablePointer<UInt8>.allocate(capacity: width * height * bytesPerPixel)
        defer { bitmapData.deallocate() }

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let ctx = CGContext(
            data: bitmapData,
            width: width, height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * bytesPerPixel,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        )!
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        var floats = [Float32]()
        floats.reserveCapacity(width * height * 3)
        for i in 0 ..< width * height {
            let r = Float32(bitmapData[i * bytesPerPixel])
            let g = Float32(bitmapData[i * bytesPerPixel + 1])
            let b = Float32(bitmapData[i * bytesPerPixel + 2])
            if normalize {
                floats.append((r - 127.5) / 128.0)
                floats.append((g - 127.5) / 128.0)
                floats.append((b - 127.5) / 128.0)
            } else {
                floats.append(r); floats.append(g); floats.append(b)
            }
        }
        return Data(bytes: floats, count: floats.count * MemoryLayout<Float32>.size)
    }

    private func parseFaces(outputTensor: Tensor,
                             origW: Float,
                             origH: Float) -> [[String: Any]] {
        let scaleX = origW / Float(yunetW)
        let scaleY = origH / Float(yunetH)
        let count  = outputTensor.shape.dimensions[1]

        var faces: [[String: Any]] = []
        outputTensor.data.withUnsafeBytes { ptr in
            let data = UnsafeBufferPointer<Float32>(
                start: ptr.baseAddress!.assumingMemoryBound(to: Float32.self),
                count: count * 15
            )
            for i in 0 ..< count {
                let base  = i * 15
                let score = data[base + 14]
                guard score >= confidenceThreshold else { continue }

                var landmarks: [[String: Double]] = []
                for j in 0 ..< 5 {
                    landmarks.append([
                        "x": Double(data[base + 4 + j * 2]     * scaleX),
                        "y": Double(data[base + 4 + j * 2 + 1] * scaleY),
                    ])
                }
                faces.append([
                    "x":         Double(data[base + 0] * scaleX),
                    "y":         Double(data[base + 1] * scaleY),
                    "width":     Double(data[base + 2] * scaleX),
                    "height":    Double(data[base + 3] * scaleY),
                    "score":     Double(score),
                    "landmarks": landmarks,
                ])
            }
        }
        return faces
    }

    // MARK: - Release
    @objc func release(_ resolve: @escaping RCTPromiseResolveBlock,
                        rejecter reject: @escaping RCTPromiseRejectBlock) {
        yunetInterpreter = nil
        mbfInterpreter   = nil
        isInitialized    = false
        resolve(true)
    }

    @objc static func requiresMainQueueSetup() -> Bool { false }
}
