import cv2
from court_detection_net import CourtDetectorNet
import numpy as np
from court_reference import CourtReference
from bounce_detector import BounceDetector
from person_detector import PersonDetector
from ball_detector import BallDetector
from utils import scene_detect
from shot_detector import ShotDetector, ShotEvent  # Add shot detector import
import argparse
import torch

def read_video(path_video):
    cap = cv2.VideoCapture(path_video)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
        else:
            break    
    cap.release()
    return frames, fps

def get_court_img():
    court_reference = CourtReference()
    court = court_reference.build_court_reference()
    court = cv2.dilate(court, np.ones((10, 10), dtype=np.uint8))
    court_img = (np.stack((court, court, court), axis=2)*255).astype(np.uint8)
    return court_img

def main(frames, scenes, bounces, ball_track, homography_matrices, kps_court, persons_top, persons_bottom,
         shot_events=None, draw_trace=False, trace=7):
    """
    :params
        frames: list of original images
        scenes: list of beginning and ending of video fragment
        bounces: list of image numbers where ball touches the ground
        ball_track: list of (x,y) ball coordinates
        homography_matrices: list of homography matrices
        kps_court: list of 14 key points of tennis court
        persons_top: list of person bboxes located in the top of tennis court
        persons_bottom: list of person bboxes located in the bottom of tennis court
        shot_events: list of ShotEvent objects detected by shot detector
        draw_trace: whether to draw ball trace
        trace: the length of ball trace
    :return
        imgs_res: list of resulting images
    """
    imgs_res = []
    width_minimap = 166
    height_minimap = 350
    is_track = [x is not None for x in homography_matrices] 
    
    # Create a dictionary for quick shot event lookup
    shot_dict = {}
    if shot_events:
        for event in shot_events:
            shot_dict[event.frame_index] = event
    
    for num_scene in range(len(scenes)):
        sum_track = sum(is_track[scenes[num_scene][0]:scenes[num_scene][1]])
        len_track = scenes[num_scene][1] - scenes[num_scene][0]

        eps = 1e-15
        scene_rate = sum_track/(len_track+eps)
        if (scene_rate > 0.5):
            court_img = get_court_img()

            for i in range(scenes[num_scene][0], scenes[num_scene][1]):
                img_res = frames[i]
                inv_mat = homography_matrices[i]

                # draw ball trajectory
                if ball_track[i][0]:
                    if draw_trace:
                        for j in range(0, trace):
                            if i-j >= 0:
                                if ball_track[i-j][0]:
                                    draw_x = int(ball_track[i-j][0])
                                    draw_y = int(ball_track[i-j][1])
                                    img_res = cv2.circle(frames[i], (draw_x, draw_y),
                                    radius=3, color=(0, 255, 0), thickness=2)
                    else:    
                        img_res = cv2.circle(img_res , (int(ball_track[i][0]), int(ball_track[i][1])), radius=5,
                                             color=(0, 255, 0), thickness=2)
                        img_res = cv2.putText(img_res, 'ball', 
                              org=(int(ball_track[i][0]) + 8, int(ball_track[i][1]) + 8),
                              fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                              fontScale=0.8,
                              thickness=2,
                              color=(0, 255, 0))

                # draw shot events
                if shot_events:
                    for event in shot_events:
                        # Draw shot marker for 30 frames (1 second at 30fps)
                        if event.frame_index <= i < event.frame_index + 30:
                            shot_x, shot_y = int(event.position[0]), int(event.position[1])
                            color = (0, 0, 255) if event.player_side == 'left' else (255, 0, 0)
                            
                            # Draw star marker
                            marker_size = 20
                            thickness = 3
                            cv2.line(img_res, (shot_x - marker_size, shot_y), 
                                    (shot_x + marker_size, shot_y), color, thickness)
                            cv2.line(img_res, (shot_x, shot_y - marker_size), 
                                    (shot_x, shot_y + marker_size), color, thickness)
                            cv2.line(img_res, (shot_x - marker_size//2, shot_y - marker_size//2), 
                                    (shot_x + marker_size//2, shot_y + marker_size//2), color, thickness)
                            cv2.line(img_res, (shot_x - marker_size//2, shot_y + marker_size//2), 
                                    (shot_x + marker_size//2, shot_y - marker_size//2), color, thickness)
                            
                            # Add text
                            cv2.putText(img_res, f'SHOT! {event.player_side.upper()}', 
                                       (shot_x + 25, shot_y - 25), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                # draw court keypoints
                if kps_court[i] is not None:
                    for j in range(len(kps_court[i])):
                        img_res = cv2.circle(img_res, (int(kps_court[i][j][0, 0]), int(kps_court[i][j][0, 1])),
                                          radius=0, color=(0, 0, 255), thickness=10)

                height, width, _ = img_res.shape

                # draw bounce in minimap
                if i in bounces and inv_mat is not None:
                    ball_point = ball_track[i]
                    ball_point = np.array(ball_point, dtype=np.float32).reshape(1, 1, 2)
                    ball_point = cv2.perspectiveTransform(ball_point, inv_mat)
                    court_img = cv2.circle(court_img, (int(ball_point[0, 0, 0]), int(ball_point[0, 0, 1])),
                                                       radius=0, color=(0, 255, 255), thickness=50)

                # draw shot in minimap
                if i in shot_dict and inv_mat is not None:
                    shot_point = np.array(shot_dict[i].position, dtype=np.float32).reshape(1, 1, 2)
                    shot_point = cv2.perspectiveTransform(shot_point, inv_mat)
                    # Draw shot as a star on minimap
                    shot_color = (0, 0, 255) if shot_dict[i].player_side == 'left' else (255, 0, 0)
                    court_img = cv2.circle(court_img, (int(shot_point[0, 0, 0]), int(shot_point[0, 0, 1])),
                                         radius=0, color=shot_color, thickness=30)

                minimap = court_img.copy()

                # draw persons
                persons = persons_top[i] + persons_bottom[i]                    
                for j, person in enumerate(persons):
                    if len(person[0]) > 0:
                        person_bbox = list(person[0])
                        img_res = cv2.rectangle(img_res, (int(person_bbox[0]), int(person_bbox[1])),
                                                (int(person_bbox[2]), int(person_bbox[3])), [255, 0, 0], 2)

                        # transmit person point to minimap
                        person_point = list(person[1])
                        person_point = np.array(person_point, dtype=np.float32).reshape(1, 1, 2)
                        person_point = cv2.perspectiveTransform(person_point, inv_mat)
                        minimap = cv2.circle(minimap, (int(person_point[0, 0, 0]), int(person_point[0, 0, 1])),
                                                           radius=0, color=(255, 0, 0), thickness=80)

                minimap = cv2.resize(minimap, (width_minimap, height_minimap))
                img_res[30:(30 + height_minimap), (width - 30 - width_minimap):(width - 30), :] = minimap
                imgs_res.append(img_res)

        else:    
            imgs_res = imgs_res + frames[scenes[num_scene][0]:scenes[num_scene][1]] 
    return imgs_res        
 
def write(imgs_res, fps, path_output_video):
    height, width = imgs_res[0].shape[:2]
    out = cv2.VideoWriter(path_output_video, cv2.VideoWriter_fourcc(*'DIVX'), fps, (width, height))
    for num in range(len(imgs_res)):
        frame = imgs_res[num]
        out.write(frame)
    out.release()    


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--path_ball_track_model', type=str, help='path to pretrained model for ball detection')
    parser.add_argument('--path_court_model', type=str, help='path to pretrained model for court detection')
    parser.add_argument('--path_bounce_model', type=str, help='path to pretrained model for bounce detection')
    parser.add_argument('--path_input_video', type=str, help='path to input video')
    parser.add_argument('--path_output_video', type=str, help='path to output video')
    parser.add_argument('--enable_shot_detection', action='store_true', help='enable shot detection')
    parser.add_argument('--shot_detection_sensitivity', type=float, default=3.0, 
                       help='shot detection sensitivity (default: 3.0 sigma)')
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    frames, fps = read_video(args.path_input_video) 
    scenes = scene_detect(args.path_input_video)    

    print('ball detection')
    ball_detector = BallDetector(args.path_ball_track_model, device)
    ball_track = ball_detector.infer_model(frames)

    print('court detection')
    court_detector = CourtDetectorNet(args.path_court_model, device)
    homography_matrices, kps_court = court_detector.infer_model(frames)

    print('person detection')
    person_detector = PersonDetector(device)
    persons_top, persons_bottom = person_detector.track_players(frames, homography_matrices, filter_players=False)

    # bounce detection
    print('bounce detection')
    bounce_detector = BounceDetector(args.path_bounce_model)
    x_ball = [x[0] for x in ball_track]
    y_ball = [x[1] for x in ball_track]
    bounces = bounce_detector.predict(x_ball, y_ball)

    # shot detection
    shot_events = None
    if args.enable_shot_detection:
        print('shot detection')
        # Convert ball track to numpy array, handling None values
        ball_positions = []
        for track in ball_track:
            if track[0] is not None and track[1] is not None:
                ball_positions.append([track[0], track[1]])
            else:
                # Use NaN for missing positions
                ball_positions.append([np.nan, np.nan])
        
        ball_positions = np.array(ball_positions)
        
        # Interpolate missing positions
        from utils import interpolate_missing_positions
        ball_positions = interpolate_missing_positions(ball_positions, max_gap=10)
        
        # Initialize shot detector
        shot_detector = ShotDetector(
            fps=fps,
            jerk_threshold_sigma=args.shot_detection_sensitivity,
            min_hit_interval_ms=100.0
        )
        
        # Detect shots
        shot_events = shot_detector.detect_shots(ball_positions)
        
        print(f'Detected {len(shot_events)} shot events:')
        for i, event in enumerate(shot_events):
            print(f'  Shot {i+1}: Frame {event.frame_index}, Time {event.timestamp:.2f}s, Player: {event.player_side}')

    imgs_res = main(frames, scenes, bounces, ball_track, homography_matrices, kps_court, persons_top, persons_bottom,
                    shot_events=shot_events, draw_trace=True)

    write(imgs_res, fps, args.path_output_video)





