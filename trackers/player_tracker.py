from ultralytics import YOLO 
import cv2
import pickle
import sys
sys.path.append('../')
from utils import measure_distance, get_center_of_bbox

class PlayerTracker:
    def __init__(self,model_path):
        self.model = YOLO(model_path)
        self.chosen_player_ids = None

    def choose_and_filter_players(self, court_keypoints, player_detections):
        player_detections_first_frame = player_detections[0]
        chosen_player = self.choose_players(court_keypoints, player_detections_first_frame)
        filtered_player_detections = []
        for player_dict in player_detections:
            filtered_player_dict = {track_id: bbox for track_id, bbox in player_dict.items() if track_id in chosen_player}
            filtered_player_detections.append(filtered_player_dict)
        return filtered_player_detections

    def choose_players(self, court_keypoints, player_dict):

        player_distances = []

        # court center
        court_center_x = (court_keypoints[0] + court_keypoints[2]) / 2
        court_center_y = (court_keypoints[1] + court_keypoints[5]) / 2

        for track_id, bbox in player_dict.items():

            player_center = get_center_of_bbox(bbox)

            distance = measure_distance(
                player_center,
                (court_center_x, court_center_y)
            )

            player_distances.append((track_id, distance))

        # sort by closest to court center
        player_distances.sort(key=lambda x: x[1])

        # choose the two closest players
        chosen_players = [player_distances[0][0], player_distances[1][0]]

        return chosen_players


    def detect_frames(self,frames, read_from_stub=False, stub_path=None):
        player_detections = []

        if read_from_stub and stub_path is not None:
            with open(stub_path, 'rb') as f:
                player_detections = pickle.load(f)
            return player_detections

        for frame in frames:
            player_dict = self.detect_frame(frame)
            player_detections.append(player_dict)
        
        if stub_path is not None:
            with open(stub_path, 'wb') as f:
                pickle.dump(player_detections, f)
        
        return player_detections

    def detect_frame(self, frame):

        results = self.model.track(frame, persist=True)[0]
        id_name_dict = results.names

        player_dict = {}

        persons = []
        rackets = []

        from utils import get_center_of_bbox, measure_distance

        for box in results.boxes:

            if box.id is None:
                continue

            track_id = int(box.id.tolist()[0])
            bbox = box.xyxy.tolist()[0]

            object_cls_id = int(box.cls.tolist()[0])
            object_cls_name = id_name_dict[object_cls_id]

            if object_cls_name == "person":
                persons.append((track_id, bbox))

            if object_cls_name == "tennis racket":
                rackets.append(bbox)

        players = []

        # match racket with closest person
        for racket in rackets:

            racket_center = get_center_of_bbox(racket)

            min_dist = float("inf")
            closest_person = None

            for person in persons:

                track_id, person_bbox = person
                person_center = get_center_of_bbox(person_bbox)

                dist = measure_distance(racket_center, person_center)

                if dist < min_dist:
                    min_dist = dist
                    closest_person = person

            if closest_person is not None and closest_person not in players:
                players.append(closest_person)

        # if racket detection fails, fallback to largest persons
        if len(players) < 2:

            persons_with_area = []
            for track_id, bbox in persons:
                x1, y1, x2, y2 = bbox
                area = (x2 - x1) * (y2 - y1)
                persons_with_area.append((track_id, bbox, area))

            persons_with_area.sort(key=lambda x: x[2], reverse=True)

            for person in persons_with_area:
                track_id, bbox, _ = person
                if (track_id, bbox) not in players:
                    players.append((track_id, bbox))

                if len(players) == 2:
                    break

        # keep only two players
        players = players[:2]
        
        # Save chosen player IDs once
        if self.chosen_player_ids is None and len(players) == 2:
            self.chosen_player_ids = [players[0][0], players[1][0]]

        # Use saved IDs for tracking
        if self.chosen_player_ids is not None:
            for track_id, bbox in persons:
                if track_id in self.chosen_player_ids:
                    player_dict[track_id] = bbox
        else:
            for player in players:
                track_id, bbox = player
                player_dict[track_id] = bbox

        return player_dict

        # for player in players:
        #     track_id, bbox = player
        #     player_dict[track_id] = bbox

        # return player_dict

    def draw_bboxes(self,video_frames, player_detections):
        output_video_frames = []
        for frame, player_dict in zip(video_frames, player_detections):
            # Draw Bounding Boxes
            for track_id, bbox in player_dict.items():
                x1, y1, x2, y2 = bbox
                cv2.putText(frame, f"Player ID: {track_id}",(int(bbox[0]),int(bbox[1] -10 )),cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            output_video_frames.append(frame)
        
        return output_video_frames