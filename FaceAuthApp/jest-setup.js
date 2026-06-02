import mockNetInfo from '@react-native-community/netinfo/jest/netinfo-mock.js';

jest.mock('@react-native-community/netinfo', () => mockNetInfo);

// Mock react-native-vision-camera
jest.mock('react-native-vision-camera', () => ({
  Camera: () => null,
  useCameraDevices: () => [],
  useCameraFormat: () => null,
  useFrameProcessor: () => null,
}));

// Mock fast-tflite
jest.mock('react-native-fast-tflite', () => ({
  loadTensorflowModel: jest.fn(),
  TensorflowModel: jest.fn(),
}));

jest.mock('react-native-quick-base64', () => ({
  byteLength: jest.fn(),
  toByteArray: jest.fn(),
  fromByteArray: jest.fn(),
}));

jest.mock('react-native-quick-crypto', () => ({
  createHash: jest.fn(() => ({ update: jest.fn().mockReturnThis(), digest: jest.fn() })),
  createCipheriv: jest.fn(),
  createDecipheriv: jest.fn(),
  randomBytes: jest.fn(),
}));

jest.mock('react-native-encrypted-storage', () => ({
  setItem: jest.fn(),
  getItem: jest.fn(),
  removeItem: jest.fn(),
  clear: jest.fn(),
}));

jest.mock('@aws-sdk/client-dynamodb', () => ({
  DynamoDBClient: jest.fn().mockImplementation(() => ({
    send: jest.fn(),
  })),
  PutItemCommand: jest.fn(),
}));
