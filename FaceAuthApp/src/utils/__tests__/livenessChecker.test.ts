import { LivenessChecker, Point } from '../livenessChecker';

describe('LivenessChecker', () => {
  it('should initialize with correct challenge', () => {
    const checker = new LivenessChecker('smile');
    expect(checker).toBeDefined();
  });

  it('should correctly process frames and pass liveness if blink and challenge are detected', () => {
    const checker = new LivenessChecker('smile');
    
    // Simulate landmarks (simplified dummy data for tests)
    const openEyeLandmarks: Point[] = new Array(468).fill({ x: 0.5, y: 0.5 });
    const closedEyeLandmarks: Point[] = new Array(468).fill({ x: 0.5, y: 0.5 });
    
    // To properly mock MediaPipe Face Mesh, we would populate indices for left/right eye.
    // E.g. Left eye: 33, 133, 160, 158, 153, 144
    // E.g. Right eye: 362, 263, 387, 385, 373, 380

    // Since our test runner doesn't have an exact face mesh mock, we can mock the inner methods
    // or test the logic indirectly.
    
    // Mock the private calculation methods for unit testing purposes
    (checker as any).calculateEAR = jest.fn()
      .mockReturnValueOnce(0.3) // Open
      .mockReturnValueOnce(0.1) // Closed (Blink)
      .mockReturnValue(0.3);    // Open again
    
    (checker as any).calculateMAR = jest.fn()
      .mockReturnValueOnce(0.1) // Not smiling
      .mockReturnValueOnce(0.1)
      .mockReturnValue(0.6);    // Smiling

    (checker as any).calculateYaw = jest.fn().mockReturnValue(0);

    let result = checker.processFrame(openEyeLandmarks, null);
    expect(result.passiveBlinkDetected).toBe(false);
    expect(result.challengeCompleted).toBe(false);
    expect(result.passed).toBe(false);

    // Frame with blink
    result = checker.processFrame(closedEyeLandmarks, null);
    // Usually EAR needs to drop below threshold, and then go up again to count as blink
    // Frame 3 (Open again)
    result = checker.processFrame(openEyeLandmarks, null);
    expect(result.passiveBlinkDetected).toBe(true);

    // Frame 4 (Smile challenge)
    result = checker.processFrame(openEyeLandmarks, null);
    expect(result.challengeCompleted).toBe(true);

    expect(result.passed).toBe(true);
    expect(result.score).toBeGreaterThan(50);
  });
});
