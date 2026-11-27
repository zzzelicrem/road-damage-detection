from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from evaluate import match
from train_faster import RoadImages


def test_matching_uses_ground_truth_once():
    boxes=torch.tensor([[0.,0.,10.,10.],[0.,0.,10.,10.]])
    result=match(boxes,torch.tensor([0,0]),boxes[:1],torch.tensor([0]))
    assert result[0].all()
    assert not result[1].any()


def test_wrong_class_is_false_positive():
    box=torch.tensor([[0.,0.,10.,10.]])
    assert not match(box,torch.tensor([1]),box,torch.tensor([0])).any()


def test_background_and_pothole(tmp_path):
    from PIL import Image
    images=tmp_path/"images"
    labels=tmp_path/"labels"
    images.mkdir()
    labels.mkdir()
    image=images/"sample.jpg"
    Image.new("RGB",(100,80)).save(image)
    lab=labels/"sample.txt"
    lab.write_text("")
    dataset=RoadImages([image])
    assert dataset[0][1]["boxes"].shape==(0,4)
    lab.write_text("3 0.5 0.5 0.2 0.25")
    target=dataset[0][1]
    assert target["labels"].tolist()==[4]
    assert target["boxes"].tolist()==[[40.,30.,60.,50.]]
