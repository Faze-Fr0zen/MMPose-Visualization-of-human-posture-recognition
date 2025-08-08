import pyrealsense2 as rs
import numpy as np
import cv2
from datetime import datetime, timedelta
import time

class camera:
    class frame:
        depth = 0
        color = 1
    def __init__(self, camera_name, width, height, frame_type):
        pass
    def start(self) :
        pass
    def stop(self):
        pass

class realsense_camera_impl:
    def __init__(self):
        #detect if there are any realsense cameras
        self._pipeline = rs.pipeline()
        self._align = rs.align(rs.stream.color)
        self._clear()

    def _clear(self):
        self._current_color_intri = None
        self._current_depth_intri = None
        self._current_color_frame = None
        self._current_depth_frame = None
        self._current_color_image = None
        self._current_depth_image = None

        self._recorder = None
        self._started = False
        pass
    @property
    def width(self):
        return self._width
    @property
    def height(self):
        return self._height
    @property
    def frame_rate(self):
        return self._frame_rate
        
    @classmethod
    def query_device(cls):
        ctx = rs.context()
        device_count = len(ctx.devices)
        return device_count 
    @classmethod
    def _get_device(cls, device_index):
        ctx = rs.context()
        device = ctx.devices[device_index]
        serial_number = device.get_info(rs.camera_info.serial_number)
        sensor_count = len(device.sensors)
        return ctx.devices[device_index]
    


    def wait_for_frame(self):
        if not self._started:
            return None, None
        frames = self._pipeline.wait_for_frames()
        aligned_frames = self._align.process(frames)
        self._current_color_frame = aligned_frames.get_color_frame()
        self._current_color_intri = self._current_color_frame.profile.as_video_stream_profile().intrinsics
        self._current_color_image = np.asanyarray(self._current_color_frame.get_data())

        self._current_depth_frame = aligned_frames.get_depth_frame()
        self._current_depth_intri = self._current_depth_frame.profile.as_video_stream_profile().intrinsics
        # print(f'current intri : {self._current_depth_intri}')
        self._current_depth_image = np.asanyarray(self._current_depth_frame.get_data())
        return self._current_color_image, self._current_depth_image
    def get_pixel_coordinate(self, x, y):
        if self._current_depth_frame is None:
            raise SystemError('Eight the camera is not stared or a frame is not ready.')
        dis = self._current_depth_frame.get_distance(x, y)
        camera_xyz = rs.rs2_deproject_pixel_to_point(self._current_depth_intri, (x, y), dis)
        camera_xyz = np.array(camera_xyz) * 1000
        return camera_xyz
    def _get_config(self, width, height, frame_rate):
        config = rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, frame_rate)
        if self._support_depth:
            config.enable_stream(rs.stream.depth, width, height, rs.format.z16, frame_rate)
        return config

def callback(frames):
    print(frames)


class realsense_camera(realsense_camera_impl):
    def __init__(self, width, height, frame_rate, device=0):
        super().__init__()

        device_count = self.query_device()
        if device_count==0:
            raise SystemError('There is no realsense cameras in this computer')
        if device>device_count:
            raise IndexError(f'device_id : {device} is out of range. ')
        
        self._support_depth = False
        self._device = self._get_device(device)
        for sensor in self._device.sensors:
            if sensor.name == 'Stereo Module':
                self._support_depth = True
                break

        self._width = width
        self._height = height
        self._frame_rate = frame_rate

        self._config = self._get_config(width, height, frame_rate)
        self._config.enable_device(self._device.get_info(rs.camera_info.serial_number))

    def start(self):
        if self._started:
            return
        profile = self._pipeline.start(self._config)
        device = profile.get_device()
        device.hardware_reset()
        self._started = True

    def stop(self):
        if not self._started:
            return
        self._pipeline.stop()
        self._clear()

    def start_recording(self, file_name):
        if not self._started:
            raise SystemError('The pipeline must start before recording.')
        if self._recorder is not None:
            raise SystemError('A recording is on.')
        else:
            device = self._pipeline.get_active_profile().get_device()
            self._recorder = rs.recorder(file_name, device)

    def stop_recording(self):
        self._recorder = None

class realsense_playback(realsense_camera_impl):
    def __init__(self, f, real_time=True):
        super().__init__()

        self._support_depth = True
        self._config = rs.config()
        self._config.enable_device_from_file(f, False)
        self._pipeline.start(self._config)

        profile = self._pipeline.get_active_profile()
        device = profile.get_device()

        self._playback = device.as_playback()
        for sensor in self._playback.sensors:
            if sensor.name == 'RGB Camera':
                profile = sensor.profiles[0].as_video_stream_profile()
                self._width = profile.width()
                self._height = profile.height()
                self._frame_rate = profile.fps()
                pass
        self._playback.set_real_time(real_time)
        duration = self._playback.get_duration() 
        self._duration = self._playback.get_duration() / timedelta(microseconds=1)

        self._paused = False
    @property
    def duration(self):
        return self._duration
    @property
    def position(self):
        position = self._playback.get_position()
        return position/1000.0
    def start(self):
        if self._started:
            self._paused = False

            return
        self._started = True
        self._paused = False
    def pause(self):
        if self._started:
            # self._playback.pause()
            self._paused = True
    def stop(self):
        if not self._started:
            return
        self._started = False
        self._paused = False
        self._pipeline.stop()
        self._clear()
    def seek(self, pos):
        time = timedelta(microseconds=pos)
        self._playback.seek(time)
        if self._playback.current_status() != rs.playback_status.playing:
            self._playback.resume()
    def is_playing(self):
        return self._playback.current_status() == rs.playback_status.playing
    def is_paused(self):
        return self._paused == True
    @property
    def current_status(self):
        return self._playback.current_status()

if __name__ == "__main__":

    rs_camera = realsense_playback('f:/video/1216_155613_1.bag', False)
    rs_camera.start()

    # Streaming loop
    try:
        start_time = time.time()
        while rs_camera.position < rs_camera.duration:
            print(rs_camera.position)
            color_image, depth_image = rs_camera.wait_for_frame()
            xyz = rs_camera.get_pixel_coordinate(320-1, 240-1)
            # print('xyz:', xyz)
            #cv2.namedWindow('Align Example', cv2.WINDOW_NORMAL)
            cv2.imshow('Align Example', color_image)
            key = cv2.waitKey(1)
            # Press esc or 'q' to close the image window
            if key & 0xFF == ord('q') or key == 27:
                cv2.destroyAllWindows()
                break
            start_time += 1/rs_camera.frame_rate

            next_frame_time = start_time - time.time()
            if next_frame_time>0:
                time.sleep(next_frame_time)
            
    finally:
        rs_camera.stop()