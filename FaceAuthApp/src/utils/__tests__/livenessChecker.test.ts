import { LivenessChecker, Point2D } from '../livenessChecker';

describe('LivenessChecker', () => {
  it('should initialize with correct challenge', () => {
    const checker = new LivenessChecker('smile');
    expect(checker).toBeDefined();
    expect(checker.challenge).toBe('smile');
  });

  const createLandmarks = (isOpen: boolean, isSmile: boolean): Point2D[] => {
    const pts: Point2D[] = new Array(468).fill({ x: 0, y: 0 });
    
    // Left eye
    pts[33] = { x: 0, y: 0 };
    pts[133] = { x: 2, y: 0 };
    if (isOpen) {
      pts[160] = { x: 1, y: 1 }; pts[158] = { x: 1, y: 1 };
      pts[144] = { x: 1, y: -1 }; pts[153] = { x: 1, y: -1 };
    } else {
      pts[160] = { x: 1, y: 0.1 }; pts[158] = { x: 1, y: 0.1 };
      pts[144] = { x: 1, y: -0.1 }; pts[153] = { x: 1, y: -0.1 };
    }

    // Right eye
    pts[263] = { x: 0, y: 0 };
    pts[362] = { x: 2, y: 0 };
    if (isOpen) {
      pts[387] = { x: 1, y: 1 }; pts[385] = { x: 1, y: 1 };
      pts[373] = { x: 1, y: -1 }; pts[380] = { x: 1, y: -1 };
    } else {
      pts[387] = { x: 1, y: 0.1 }; pts[385] = { x: 1, y: 0.1 };
      pts[373] = { x: 1, y: -0.1 }; pts[380] = { x: 1, y: -0.1 };
    }

    // Cheeks
    pts[234] = { x: 0, y: 0 };
    pts[454] = { x: 100, y: 0 };

    // Mouth
    if (isSmile) {
      pts[61] = { x: 30, y: 0 }; pts[291] = { x: 70, y: 0 };
      pts[13] = { x: 50, y: 10 }; pts[14] = { x: 50, y: 0 }; // mh = 10
    } else {
      pts[61] = { x: 40, y: 0 }; pts[291] = { x: 60, y: 0 };
      pts[13] = { x: 50, y: 2 }; pts[14] = { x: 50, y: 0 }; // mh = 2
    }

    // Nose
    pts[1] = { x: 50, y: 0 };

    return pts;
  };

  it('should correctly process frames and pass liveness if blink and challenge are detected', () => {
    const checker = new LivenessChecker('smile');
    
    // Frame 1: Open, Not smiling
    let result = checker.processFrame(createLandmarks(true, false), null);
    expect(result.passiveBlinkDetected).toBe(false);
    expect(result.challengeCompleted).toBe(false);

    // Frame 2 & 3: Closed (Blinking needs 2 consecutive closed frames)
    checker.processFrame(createLandmarks(false, false), null);
    result = checker.processFrame(createLandmarks(false, false), null);
    expect(result.passiveBlinkDetected).toBe(false); // Only registers when opened again

    // Frame 4: Open again -> Blink counted!
    result = checker.processFrame(createLandmarks(true, false), null);
    expect(result.passiveBlinkDetected).toBe(true);
    expect(result.challengeCompleted).toBe(false); // Still not smiling

    // Frame 5: Open, Smiling
    result = checker.processFrame(createLandmarks(true, true), null);
    expect(result.challengeCompleted).toBe(true);
    expect(result.passed).toBe(true);
    expect(result.score).toBeGreaterThanOrEqual(80); // Blink(30) + Smile(50) = 80
  });

  const createTurnLandmarks = (direction: 'left' | 'right' | 'center'): Point2D[] => {
    const pts: Point2D[] = new Array(468).fill({ x: 0, y: 0 });
    
    // Fill required points to prevent crashes
    const defaultPts = createLandmarks(true, false);
    for(let i=0; i<defaultPts.length; i++) pts[i] = defaultPts[i];

    // Cheeks for width
    pts[234] = { x: 0, y: 0 };  // left cheek
    pts[454] = { x: 100, y: 0 }; // right cheek, width = 100

    if (direction === 'left') {
      pts[1] = { x: 20, y: 0 }; // Offset: (20 - 50) / 100 = -0.3 (< -0.18)
    } else if (direction === 'right') {
      pts[1] = { x: 80, y: 0 }; // Offset: (80 - 50) / 100 = 0.3 (> 0.18)
    } else {
      pts[1] = { x: 50, y: 0 }; // Offset: 0
    }

    return pts;
  };

  it('should detect turn_left challenge', () => {
    const checker = new LivenessChecker('turn_left');
    let result = checker.processFrame(createTurnLandmarks('center'), null);
    expect(result.challengeCompleted).toBe(false);

    result = checker.processFrame(createTurnLandmarks('left'), null);
    expect(result.challengeCompleted).toBe(true);
  });

  it('should detect turn_right challenge', () => {
    const checker = new LivenessChecker('turn_right');
    let result = checker.processFrame(createTurnLandmarks('center'), null);
    expect(result.challengeCompleted).toBe(false);

    result = checker.processFrame(createTurnLandmarks('right'), null);
    expect(result.challengeCompleted).toBe(true);
  });

  it('should pass texture check for high variance crops', () => {
    const checker = new LivenessChecker('smile');
    
    const crop = new Uint8Array(64 * 64 * 4);
    for (let i = 0; i < crop.length; i += 4) {
      const val = Math.random() > 0.5 ? 255 : 0;
      crop[i] = val;
      crop[i+1] = val;
      crop[i+2] = val;
      crop[i+3] = 255;
    }

    const result = checker.processFrame(createLandmarks(true, true), crop);
    expect(result.textureOK).toBe(true);
    expect(result.score).toBeGreaterThanOrEqual(70);
  });
});
