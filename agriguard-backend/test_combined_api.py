import unittest
from io import BytesIO
from unittest.mock import patch
from PIL import Image
import app

def image_file(fmt='PNG'):
    stream = BytesIO()
    Image.new('RGB', (64, 64), (100, 140, 70)).save(stream, fmt)
    stream.seek(0)
    return stream

def prediction(label):
    return ([{'label': label, 'display_name': label, 'confidence': .9}, {'label': 'other', 'display_name': 'other', 'confidence': .05}], 'test.pt', 'test', 1.0)

class CombinedApiTests(unittest.TestCase):
    def setUp(self): self.client = app.app.test_client()
    def post(self, stream=None): return self.client.post('/predict', data={'image': (stream or image_file(), 'leaf.png')}, content_type='multipart/form-data')
    @patch.object(app, 'models_loaded', True)
    @patch.object(app, 'predict')
    def test_agreement(self, predict):
        predict.side_effect = [prediction('tomato_blight'), prediction('tomato_blight')]
        response = self.post()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json['agreed'])
        self.assertEqual(response.json['diagnosis']['label'], 'tomato_blight')
        self.assertEqual(len(response.json['models']), 2)
        self.assertTrue(response.json['image_quality']['too_blurry'])
    @patch.object(app, 'models_loaded', True)
    @patch.object(app, 'predict')
    def test_disagreement(self, predict):
        predict.side_effect = [prediction('a'), prediction('b')]
        response = self.post()
        self.assertFalse(response.json['agreed'])
        self.assertIsNone(response.json['diagnosis'])
    @patch.object(app, 'models_loaded', True)
    def test_invalid_uploads(self):
        self.assertEqual(self.client.post('/predict').status_code, 400)
        self.assertEqual(self.post(BytesIO(b'not an image')).status_code, 400)
        self.assertEqual(self.post(image_file('GIF')).status_code, 400)
    @patch.object(app, 'models_loaded', False)
    def test_unavailable(self):
        self.assertEqual(self.post().status_code, 503)
        self.assertEqual(self.client.get('/health').status_code, 503)
    def test_home_has_upload(self):
        self.assertIn(b'Take or upload photo', self.client.get('/').data)
        self.assertIn(b'Take or upload photo', self.client.get('/analyze').data)

    def test_report_rejects_invalid_data(self):
        self.assertEqual(self.client.post('/report', json={'models': []}).status_code, 400)

    @patch.object(app, 'groq_key', return_value='test-key')
    @patch.object(app.requests, 'post')
    def test_report_provider(self, post, key):
        post.return_value.json.return_value = {'choices': [{'message': {'content': 'Ask an expert.'}}]}
        data = {'models': [{'model': 'cnn', 'label': 'apple_leaf', 'confidence': .8}, {'model': 'yolo', 'label': 'apple_leaf', 'confidence': .9}], 'uncertain': True, 'quality_issues': []}
        response = self.client.post('/report', json=data)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['report'], 'Ask an expert.')
        self.assertNotIn('image', str(post.call_args))

    @patch.object(app, 'groq_key', return_value='test-key')
    @patch.object(app.requests, 'post', side_effect=app.requests.Timeout)
    def test_report_provider_failure(self, post, key):
        data = {'models': [{'model': 'cnn', 'label': 'apple_leaf', 'confidence': .8}, {'model': 'yolo', 'label': 'apple_leaf', 'confidence': .9}]}
        response = self.client.post('/report', json=data)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['source'], 'local')

if __name__ == '__main__': unittest.main()
