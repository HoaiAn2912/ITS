import unittest
from unittest.mock import patch

from src.review import server


class FakeCursor:
    def __init__(self, row):
        self.row = row
        self.updated = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def execute(self, sql, params):
        if sql.startswith('UPDATE'):
            self.updated = params

    def fetchone(self):
        return self.row


class FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor
        self.committed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def cursor(self):
        return self._cursor

    def commit(self):
        self.committed = True


class FakeBoxCursor(FakeCursor):
    def __init__(self, boxes):
        super().__init__({'image_id': 17})
        self.boxes = boxes
        self.inserted = None

    def fetchall(self):
        return self.boxes

    def execute(self, sql, params):
        if sql.startswith('INSERT'):
            self.inserted = params


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.row = {'image_id': 17, 'label_source': 'rule_auto', 'congestion_binary': 0,
                    'congestion_level': 1, 'verified_by': None, 'verified_at': None}
        self.payload = {'reviewer': 'Nguyen A', 'congestion_level': 2, 'confirmed': True,
                        'version': server.label_version(self.row)}

    def test_requires_visual_confirmation_and_consistent_level(self):
        for change in ({'confirmed': False}, {'congestion_level': 3},
                       {'congestion_level': True}, {'reviewer': '  '}):
            with self.subTest(change=change):
                with self.assertRaises(server.ReviewError):
                    server.save_review('v1_pcu_area', 17, self.payload | change)

    def test_save_is_atomic_and_rejects_stale_tab(self):
        cursor = FakeCursor(self.row)
        conn = FakeConnection(cursor)
        with patch.object(server, 'connect', return_value=conn), \
             patch.object(server, 'get_item', return_value={'image_id': 17}):
            self.assertEqual(server.save_review('v1_pcu_area', 17, self.payload), {'image_id': 17})
        self.assertEqual(cursor.updated, (1, 2, 'Nguyen A', 17, 'v1_pcu_area'))
        self.assertTrue(conn.committed)
        stale = self.payload | {'version': '0' * 64}
        cursor = FakeCursor(self.row)
        conn = FakeConnection(cursor)
        with patch.object(server, 'connect', return_value=conn):
            with self.assertRaisesRegex(server.ReviewError, 'cửa sổ khác') as error:
                server.save_review('v1_pcu_area', 17, stale)
        self.assertEqual(error.exception.status, 409)
        self.assertIsNone(cursor.updated)
        self.assertFalse(conn.committed)

    def test_image_path_rejects_escape(self):
        cursor = FakeCursor({'file_path': '../outside.jpg', 'dataset_source': 'image_ds'})
        with patch.object(server, 'connect', return_value=FakeConnection(cursor)):
            with self.assertRaises(server.ReviewError):
                server.image_path('v1_pcu_area', 17)

    def test_manual_box_validation_and_atomic_insert(self):
        self.assertEqual(server.validate_box({'class_id': 1, 'x_center': .5, 'y_center': .5,
                                               'width': .2, 'height': .3})['class_id'], 1)
        for change in ({'class_id': 4}, {'width': .0001}, {'x_center': .99},
                       {'height': float('nan')}, {'width': True}):
            payload = {'class_id': 1, 'x_center': .5, 'y_center': .5,
                       'width': .2, 'height': .3} | change
            with self.subTest(change=change), self.assertRaises(server.ReviewError):
                server.validate_box(payload)
        old = {'annotation_id': 1, 'class_id': 0, 'x_center': .15, 'y_center': .15,
               'width': .1, 'height': .1}
        payload = {'class_id': 1, 'x_center': .5, 'y_center': .5, 'width': .2,
                   'height': .3, 'boxes_version': server.boxes_version([old])}
        cursor = FakeBoxCursor([old]); conn = FakeConnection(cursor)
        with patch.object(server, 'connect', return_value=conn), \
             patch.object(server, 'get_item', return_value={'image_id': 17}):
            server.add_box('v1_pcu_area', 17, payload)
        self.assertEqual(cursor.inserted, (17, 1, .5, .5, .2, .3))
        self.assertTrue(conn.committed)

        for change, expected in [({'boxes_version': '0'*64}, 'cửa sổ khác'),
                                 ({'x_center': .15, 'y_center': .15, 'width': .1,
                                   'height': .1}, 'gần trùng')]:
            cursor = FakeBoxCursor([old]); conn = FakeConnection(cursor)
            with patch.object(server, 'connect', return_value=conn):
                with self.assertRaisesRegex(server.ReviewError, expected):
                    server.add_box('v1_pcu_area', 17, payload | change)
            self.assertIsNone(cursor.inserted)
            self.assertFalse(conn.committed)


if __name__ == '__main__':
    unittest.main()
