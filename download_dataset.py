from roboflow import Roboflow

rf = Roboflow(api_key="WAQEn4I1E0fVPAIT4Gl1")
project = rf.workspace("workspace-name").project("fabric-defect-detection")
dataset = project.version(1).download("yolov8")


