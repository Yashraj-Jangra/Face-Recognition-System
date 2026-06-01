# Datalake 3.0 Integration Guide

## Overview

This guide explains how to integrate FaceAuth into an existing React Native codebase (Datalake 3.0).
The integration is modular — you add the native modules, copy the service files, and drop in the screens.

---

## Step 1 — Copy Native Modules

### Android
Copy these files into your Datalake 3.0 Android project:

```
FaceAuthApp/android/app/src/main/java/com/datalake/faceauth/
├── FaceRecognitionModule.kt   → copy to your android/.../java/com/yourpackage/
└── FaceRecognitionPackage.kt  → copy to same location
```

Register in `MainApplication.kt`:
```kotlin
packageList = PackageList(this).packages.apply {
    add(FaceRecognitionPackage())
}
```

Add to `android/app/build.gradle` dependencies:
```groovy
implementation 'org.tensorflow:tensorflow-lite:2.14.0'
implementation 'org.tensorflow:tensorflow-lite-gpu:2.14.0'
implementation 'org.tensorflow:tensorflow-lite-support:0.4.4'
```

Add to `android/app/build.gradle` android block:
```groovy
androidResources { noCompress 'tflite' }
```

### iOS
Copy these files:
```
FaceAuthApp/ios/FaceAuthApp/
├── FaceRecognitionModule.swift → copy to your iOS target
└── FaceRecognitionModule.m    → copy to same location
```

Add to `ios/Podfile`:
```ruby
pod 'TensorFlowLiteSwift', '~> 2.14.0', :subspecs => ['Metal']
```

Then run: `cd ios && pod install`

---

## Step 2 — Copy Model Assets

```bash
# Android
cp models/yunet.tflite                android/app/src/main/assets/
cp models/mobilefacenet_int8.tflite   android/app/src/main/assets/

# iOS (drag into Xcode project → Copy items if needed ✓)
cp models/yunet.tflite                ios/YourApp/
cp models/mobilefacenet_int8.tflite   ios/YourApp/
```

---

## Step 3 — Copy JS/TS Services

Copy these into your Datalake 3.0 `src/` folder:

```
src/native/FaceRecognitionModule.ts
src/services/EmbeddingDB.ts
src/services/SyncQueue.ts
src/services/AWSSync.ts
src/services/schema.ts
src/utils/livenessChecker.ts
src/utils/cosineDistance.ts
src/utils/crypto.ts
```

---

## Step 4 — Install JS Dependencies

```bash
npm install react-native-vision-camera react-native-sqlite-storage \
  @nozbe/watermelondb react-native-encrypted-storage \
  @react-native-community/netinfo @aws-sdk/client-s3 @aws-sdk/client-dynamodb \
  react-native-uuid
```

---

## Step 5 — Initialize on App Start

In your root component or app startup:
```typescript
import { initializeModels } from './src/native/FaceRecognitionModule';
import { EmbeddingDB } from './src/services/EmbeddingDB';
import { startAutoSync } from './src/services/AWSSync';

// In your App component's useEffect:
await initializeModels();               // Load TFLite models
await EmbeddingDB.getInstance().init(); // Open SQLite DB
const stopSync = startAutoSync();       // Start network watcher
```

---

## Step 6 — Use in Attendance Flow

```typescript
import { detectFace, getEmbedding } from './src/native/FaceRecognitionModule';
import { EmbeddingDB } from './src/services/EmbeddingDB';
import { findBestMatch } from './src/utils/cosineDistance';
import { LivenessChecker, randomChallenge } from './src/utils/livenessChecker';
import { enqueueAttendance } from './src/services/SyncQueue';

// 1. Get camera frame as base64 JPEG
const detection = await detectFace(base64Frame);

// 2. Check liveness across multiple frames
const checker = new LivenessChecker(randomChallenge());
const result = checker.processFrame(landmarks);

// 3. On liveness pass → get embedding
if (result.passed) {
  const embedding = await getEmbedding(croppedFaceBase64);
  const gallery   = await EmbeddingDB.getInstance().getAllEmbeddings();
  const match     = findBestMatch(embedding, gallery.map(f => ({
    personnelId: f.personnelId, embedding: f.embedding
  })));

  if (match) {
    // 4. Log attendance to offline queue
    await enqueueAttendance({
      personnelId:   match.personnelId,
      similarity:    match.similarity,
      livenessScore: result.score,
      challengeType: result.challenge,
      deviceId:      'your-device-id',
    });
  }
}
```

---

## AWS Infrastructure Setup

Create these resources in `ap-south-1`:

### DynamoDB Table
```
Table name: faceauth-attendance
Partition key: id (String)
Billing: On-demand
```

### S3 Bucket
```
Bucket name: datalake-faceauth-embeddings
Block all public access: ON
Server-side encryption: SSE-S3
```

### IAM Policy for App User
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["dynamodb:PutItem"],
      "Resource": "arn:aws:dynamodb:ap-south-1:*:table/faceauth-attendance"
    },
    {
      "Effect": "Allow",
      "Action": ["s3:PutObject"],
      "Resource": "arn:aws:s3:::datalake-faceauth-embeddings/*"
    }
  ]
}
```

> **Production recommendation:** Replace IAM key-based auth with [AWS Cognito Identity Pools](https://docs.aws.amazon.com/cognito/latest/developerguide/identity-pools.html) for zero-credential mobile auth.
