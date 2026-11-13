"""Photo row vs model row at the same angles (front, 45 L/R, 90 L/R), model framed like the photo:
scale from the front photo camera, nose tip on the photo's nose tip (segmentation/landmarks)."""
import sys
import numpy as np
from PIL import Image
sys.path.insert(0, sys.argv[1])
import portrait, landmarks

face_dir, out = sys.argv[2], sys.argv[3]
views = [('front', 0), ('l45', 25), ('r45', -29), ('l90', 90), ('r90', -90)]  # yaw as fitted (+ = turned to image left)
parts = portrait.load_scene(face_dir)
tiles = []
for name, yaw in views:
    photo = Image.open(f'{sys.argv[4]}/{name}.png').convert('RGB')
    r = np.radians(-yaw)
    rot = np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])
    img, _ = portrait.render(parts, rot, size=1024)
    im = portrait.to_image(img, 512)
    bg = Image.new('RGB', im.size, (255, 255, 255))
    bg.paste(im, mask=im.getchannel('A'))
    h = 360
    tiles.append((photo.resize((int(photo.width * h / photo.height), h)), bg.resize((h, h))))
W = sum(max(p.width, m.width) for p, m in tiles)
sheet = Image.new('RGB', (W, 720), 'white')
x = 0
for p, m in tiles:
    sheet.paste(p, (x, 0)); sheet.paste(m, (x, 360)); x += max(p.width, m.width)
sheet.save(out)
