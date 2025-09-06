import cv2
import numpy as np
import mediapipe as mp
import random
import time
import os


class FlappyBird:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        )

        self.screen_width = 1920
        self.screen_height = 1080
        self.bird_x = 300
        self.bird_y = self.screen_height // 2
        self.bird_radius = 45
        self.pipe_width = 150
        self.pipe_gap = 250
        self.pipe_speed = 8
        self.base_pipe_speed = 8
        self.max_pipe_speed = 50
        self.score = 0
        self.high_score = self.load_high_score()
        self.game_over = False
        self.game_started = False
        self.game_over_time = 0

        self.bird_img = self.load_bird_image()

        self.pipes = []
        self.spawn_pipe()

        self.bird_color = (0, 255, 255)
        self.pipe_color = (0, 0, 100)
        self.text_color = (255, 255, 255)

    def load_high_score(self):
        try:
            with open("high_score.txt", "r") as f:
                return int(f.read().strip())
        except (FileNotFoundError, ValueError):
            return 0

    def save_high_score(self):
        try:
            with open("high_score.txt", "w") as f:
                f.write(str(self.high_score))
        except:
            pass

    def load_bird_image(self):
        try:
            img_path = os.path.join("assets", "abdo.png")
            img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            if img is not None:
                size = self.bird_radius * 2
                img = cv2.resize(img, (size, size))
                return img
        except:
            pass
        return None

    def draw_brick_pattern(self, frame, x, y, width, height, brick_color):
        brick_height = 40
        brick_width = 60
        mortar_color = (255, 255, 255)

        cv2.rectangle(frame, (x, y), (x + width, y + height), brick_color, -1)

        for row in range(brick_height, height, brick_height):
            offset = (brick_width // 2) if (row // brick_height) % 2 else 0
            for col in range(-offset, width + brick_width, brick_width):
                line_x = x + col
                if x < line_x < x + width - 1:
                    cv2.line(
                        frame,
                        (line_x, y + row - brick_height),
                        (line_x, y + min(row, height)),
                        mortar_color,
                        1,
                    )
            if 0 < row < height:
                cv2.line(
                    frame, (x + 1, y + row), (x + width - 1, y + row), mortar_color, 1
                )

    def spawn_pipe(self):
        gap_center = random.randint(200, self.screen_height - 200)
        gap_top = gap_center - self.pipe_gap // 2
        gap_bottom = gap_center + self.pipe_gap // 2
        self.pipes.append([self.screen_width, gap_top, gap_bottom, False])

    def update_pipes(self):
        self.pipe_speed = min(
            self.base_pipe_speed + (self.score // 5), self.max_pipe_speed
        )

        for pipe in self.pipes[:]:
            pipe[0] -= self.pipe_speed

            if pipe[0] + self.pipe_width < 0:
                self.pipes.remove(pipe)

        if len(self.pipes) == 0 or self.pipes[-1][0] < self.screen_width - 600:
            self.spawn_pipe()

    def check_collision(self):
        if (
            self.bird_y - self.bird_radius <= 0
            or self.bird_y + self.bird_radius >= self.screen_height
        ):
            return True

        for pipe in self.pipes:
            pipe_x, gap_top, gap_bottom, _ = pipe

            if (
                pipe_x < self.bird_x + self.bird_radius
                and pipe_x + self.pipe_width > self.bird_x - self.bird_radius
            ):

                if (
                    self.bird_y - self.bird_radius < gap_top
                    or self.bird_y + self.bird_radius > gap_bottom
                ):
                    return True

        return False

    def update_score(self):
        for pipe in self.pipes:
            if not pipe[3] and pipe[0] + self.pipe_width < self.bird_x:
                pipe[3] = True
                self.score += 1

                if self.score > self.high_score:
                    self.high_score = self.score
                    self.save_high_score()

    def draw_game(self, frame):
        for pipe in self.pipes:
            pipe_x, gap_top, gap_bottom, _ = pipe

            self.draw_brick_pattern(
                frame, pipe_x, 0, self.pipe_width, gap_top, self.pipe_color
            )

            self.draw_brick_pattern(
                frame,
                pipe_x,
                gap_bottom,
                self.pipe_width,
                self.screen_height - gap_bottom,
                self.pipe_color,
            )

        bird_center_x = int(self.bird_x)
        bird_center_y = int(self.bird_y)

        if self.bird_img is not None:
            img_h, img_w = self.bird_img.shape[:2]

            start_x = max(0, bird_center_x - img_w // 2)
            start_y = max(0, bird_center_y - img_h // 2)
            end_x = min(frame.shape[1], start_x + img_w)
            end_y = min(frame.shape[0], start_y + img_h)

            img_start_x = max(0, img_w // 2 - bird_center_x)
            img_start_y = max(0, img_h // 2 - bird_center_y)
            img_end_x = img_start_x + (end_x - start_x)
            img_end_y = img_start_y + (end_y - start_y)

            if self.bird_img.shape[2] == 4:
                roi = frame[start_y:end_y, start_x:end_x]
                bird_roi = self.bird_img[img_start_y:img_end_y, img_start_x:img_end_x]

                if roi.shape[:2] == bird_roi.shape[:2]:
                    alpha = bird_roi[:, :, 3] / 255.0
                    alpha = np.stack([alpha] * 3, axis=-1)

                    roi_blended = roi * (1 - alpha) + bird_roi[:, :, :3] * alpha
                    frame[start_y:end_y, start_x:end_x] = roi_blended.astype(np.uint8)
            else:
                if start_y < end_y and start_x < end_x:
                    frame[start_y:end_y, start_x:end_x] = self.bird_img[
                        img_start_y:img_end_y, img_start_x:img_end_x, :3
                    ]
        else:
            # Fallback to original circle bird
            cv2.circle(
                frame,
                (bird_center_x, bird_center_y),
                self.bird_radius,
                self.bird_color,
                -1,
            )
            cv2.circle(
                frame,
                (bird_center_x, bird_center_y),
                self.bird_radius,
                (0, 200, 200),
                3,
            )

            eye_x = bird_center_x + 10
            eye_y = bird_center_y - 8
            cv2.circle(frame, (eye_x, eye_y), 5, (0, 0, 0), -1)
            cv2.circle(frame, (eye_x + 2, eye_y - 2), 2, (255, 255, 255), -1)

        cv2.putText(
            frame,
            f"SCORE: {self.score}",
            (50, 80),
            cv2.FONT_HERSHEY_DUPLEX,
            2,
            self.text_color,
            3,
        )

        cv2.putText(
            frame,
            f"HIGH SCORE: {self.high_score}",
            (50, 130),
            cv2.FONT_HERSHEY_DUPLEX,
            1.5,
            (0, 255, 0),
            3,
        )

        if not self.game_started:
            cv2.putText(
                frame,
                "RAISE YOUR HAND TO START",
                (self.screen_width // 2 - 300, self.screen_height // 2 + 100),
                cv2.FONT_HERSHEY_DUPLEX,
                1.5,
                self.text_color,
                2,
            )
            cv2.putText(
                frame,
                "CONTROL BIRD WITH HAND HEIGHT",
                (self.screen_width // 2 - 350, self.screen_height // 2 + 150),
                cv2.FONT_HERSHEY_DUPLEX,
                1.2,
                self.text_color,
                2,
            )

        if self.game_over:
            overlay = frame.copy()
            cv2.rectangle(
                overlay, (0, 0), (self.screen_width, self.screen_height), (0, 0, 0), -1
            )
            cv2.addWeighted(frame, 0.3, overlay, 0.7, 0, frame)

            cv2.putText(
                frame,
                "GAME OVER!",
                (self.screen_width // 2 - 200, self.screen_height // 2 - 50),
                cv2.FONT_HERSHEY_DUPLEX,
                3,
                (0, 0, 255),
                4,
            )
            cv2.putText(
                frame,
                f"FINAL SCORE: {self.score}",
                (self.screen_width // 2 - 180, self.screen_height // 2 + 20),
                cv2.FONT_HERSHEY_DUPLEX,
                2,
                self.text_color,
                3,
            )
            cv2.putText(
                frame,
                "PRESS 'R' TO RESTART OR 'Q' TO QUIT",
                (self.screen_width // 2 - 350, self.screen_height // 2 + 100),
                cv2.FONT_HERSHEY_DUPLEX,
                1.2,
                self.text_color,
                2,
            )

            time_remaining = 3 - (time.time() - self.game_over_time)
            if time_remaining > 0:
                cv2.putText(
                    frame,
                    f"AUTO-RESTART IN {int(time_remaining + 1)} SECONDS...",
                    (self.screen_width // 2 - 300, self.screen_height // 2 + 150),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1.2,
                    (255, 255, 0),
                    2,
                )

    def reset_game(self):
        self.bird_y = self.screen_height // 2
        self.score = 0
        self.game_over = False
        self.game_started = False
        self.game_over_time = 0
        self.pipe_speed = self.base_pipe_speed
        self.pipes = []
        self.spawn_pipe()

    def run(self):
        cv2.namedWindow("Flappy Bird - Hand Control", cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty(
            "Flappy Bird - Hand Control", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
        )

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (self.screen_width, self.screen_height))
            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)

            hand_detected = False
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    finger_tip = hand_landmarks.landmark[8]
                    hand_y = int(finger_tip.y * self.screen_height)
                    hand_detected = True

                    if not self.game_started and not self.game_over:
                        self.game_started = True

                    if self.game_started and not self.game_over:
                        target_y = hand_y
                        self.bird_y += (target_y - self.bird_y) * 0.3

                    # Draw hand tracking point
                    cv2.circle(
                        frame,
                        (int(finger_tip.x * self.screen_width), hand_y),
                        10,
                        (255, 0, 255),
                        -1,
                    )

            if self.game_started and not self.game_over:
                if not hand_detected:
                    self.bird_y += 5

                self.update_pipes()
                self.update_score()

                if self.check_collision():
                    self.game_over = True
                    self.game_over_time = time.time()

            if self.game_over and time.time() - self.game_over_time >= 3:
                self.reset_game()

            self.draw_game(frame)

            cv2.imshow("Flappy Bird - Hand Control", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r") and self.game_over:
                self.reset_game()

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    game = FlappyBird()
    game.run()
