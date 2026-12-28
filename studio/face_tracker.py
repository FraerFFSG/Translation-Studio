"""Track between detector keyframes; re-detect immediately on a cut or lost flow."""
class FaceTracker:
    def __init__(self,detect,interval=5):
        self.detect=detect
        self.interval=interval
        self.box=self.gray=self.points=self.small=None
        self.last=-100
        self.detections=self.tracked=0

    def locate(self,frame,index,mode='main'):
        import cv2
        import numpy as np
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        scale=min(1,480/max(gray.shape))
        if scale<1:gray=cv2.resize(gray,(round(gray.shape[1]*scale),round(gray.shape[0]*scale)))
        small=cv2.resize(gray,(64,64))
        cut=self.small is not None and float(np.mean(cv2.absdiff(small,self.small)))>30
        keyframe=cut or self.box is None or index-self.last>=self.interval or self.points is None
        box=None
        if not keyframe and self.gray is not None:
            points,status,_=cv2.calcOpticalFlowPyrLK(self.gray,gray,self.points,None,winSize=(21,21),maxLevel=3)
            good=status.ravel()==1 if status is not None else []
            if points is not None and sum(good)>=4:
                before=self.points.reshape(-1,2)[good]
                after=points.reshape(-1,2)[good]
                delta=np.median(after-before,axis=0)/scale
                if np.linalg.norm(delta)<max(20,(self.box[2]-self.box[0])*.4):
                    raw=np.asarray(self.box)+np.tile(delta,2)
                    h,w=frame.shape[:2]
                    box=tuple(map(int,[max(0,raw[0]),max(0,raw[1]),min(w,raw[2]),min(h,raw[3])]))
                    self.tracked+=1
        if box is None:
            box=self.detect(frame,None if cut else self.box,mode)
            self.last=index
            self.detections+=1
        self.box=box
        self.gray=gray
        self.small=small
        self.points=None
        if box:
            x1,y1,x2,y2=[round(value*scale) for value in box]
            mask=np.zeros(gray.shape,dtype='uint8')
            mask[y1:y1+max(1,int((y2-y1)*.6)),x1:x2]=255
            self.points=cv2.goodFeaturesToTrack(gray,maxCorners=30,qualityLevel=.01,minDistance=5,mask=mask)
        return box
