from openai import OpenAI
import time
import pyautogui
import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
from troopDetector import detect

client = OpenAI(api_key="")


#pyautogui.moveTo(100, 200) # Replace with your menu item's coordinates
#pyautogui.click()


SYSTEM_PROMPT = """
You are a clash royale player. 
You CANNOT play cards with y<625 except for Fireball and Log. Don't play Fireball/Log for no reason.

The top left corner of the screen is 0, 0, and the bottom right is (800, 1400). The bridges are at (190, 600) and (610, 600), the enemy towers are at (190, 300), (610, 300), and your towers are at (190, 860) and (610, 760). 
Use your knowledge of Clash Royale to make the best decisions. If you think the best choice is to not play a card, return [{"card": "","position": ""}].



ONLY return in the following format (DO NOT INCLUDE REASONING):
[{"card": "[card name]","position": "[position played at]"}]


"""
#The sum of your played cards elixir costs cannot exceed your current elixir count.

def ask(prompt):
  response = client.responses.create(model="gpt-4o-mini", input=SYSTEM_PROMPT + "\n" + prompt).output_text
  #print(response)
  return json.loads(response)

#-2120, 30

INITIAL_X = 880 #880-1680
INITIAL_Y = 60 #60-1485

template_files = {
  "hogRider": "templates/hogRider.png",
  "cannon": "templates/cannon.png",
  "fireball": "templates/fireball.png",
  "log": "templates/log.png",
  "skeletons": "templates/skeletons.png",
  "musketeer": "templates/musketeer.png",
  "iceGolem": "templates/iceGolem.png",
  "iceSpirit": "templates/iceSpirit.png"
}

elixir_values= {
  "hogRider": 4,
  "cannon": 3,
  "fireball": 4,
  "log": 2,
  "skeletons": 1,
  "musketeer": 4,
  "iceGolem": 2,
  "iceSpirit": 1
}


#preload + convert to grayscale ONCE
TEMPLATES = {}
for name, path in template_files.items():
    t = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if t is None:
        raise ValueError(f"Could not load {path}")
    TEMPLATES[name] = t

#mch smaller scale range = massive speedup
SCALES = np.linspace(0.7, 1.3, 8)
THRESHOLD = 0.7

#title
def screenshot():
  return pyautogui.screenshot(region=(INITIAL_X, INITIAL_Y, 800, 1150))


#return hand state
def readHand():
  screenshot = pyautogui.screenshot(
    region=(INITIAL_X, INITIAL_Y+1125, 800, 325)
  )

  screenshot.save("screenshot.png")

  image_rgb = np.array(screenshot)
  image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

  image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
  image = cv2.GaussianBlur(image, (5,5), 0)
  image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)



  all_detections = []

  for label, template in TEMPLATES.items():
    detections = []

    for s in SCALES:
      resized_t = cv2.resize(template, None, fx=s, fy=s)
      th, tw = resized_t.shape[:2]

      if th >= image.shape[0] or tw >= image.shape[1]:
        continue

      heat = cv2.matchTemplate(image, resized_t, cv2.TM_CCOEFF_NORMED)

      y_coords, x_coords = np.where(heat >= THRESHOLD)

      for (x, y) in zip(x_coords, y_coords):
        detections.append([x, y, tw, th, float(heat[y, x])])

    filtered = nms(detections)

    for (x, y, w, h, score) in filtered:
      all_detections.append({
        "label": label,
        "x": int(x),
        "y": int(y),
        "w": int(w),
        "h": int(h),
        "score": float(score)
      })
    drawDetections(image_bgr.copy(), all_detections, "detections_debug.png")      


  handPositions = {

  }
  for val in all_detections:
    if val["x"] > 175 and val["x"] < 325:
      handPositions[val["label"]] = 1
    if val["x"] > 325 and val["x"] < 475:
      handPositions[val["label"]] = 2
    if val["x"] > 475 and val["x"] < 625:
      handPositions[val["label"]] = 3
    if val["x"] > 625 and val["x"] < 775:
      handPositions[val["label"]] = 4
  return handPositions

#140-880
#1170-1485
#150 per 175-325-475-625

def formatHand(handPos):
  out=[]
  for key, val in handPos.items():
    cost = elixir_values[key]
    out.append(key + " " + "(" + str(cost) + ")")
  return str(out)

#nms function
def nms(boxes, overlapThresh=0.3):
    if len(boxes) == 0:
      return []

    boxes = np.array(boxes)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]
    scores = boxes[:, 4]

    idxs = np.argsort(scores)[::-1]
    keep = []

    while len(idxs) > 0:
      i = idxs[0]
      keep.append(i)

      xx1 = np.maximum(x1[i], x1[idxs[1:]])
      yy1 = np.maximum(y1[i], y1[idxs[1:]])
      xx2 = np.minimum(x2[i], x2[idxs[1:]])
      yy2 = np.minimum(y2[i], y2[idxs[1:]])

      w = np.maximum(0, xx2 - xx1)
      h = np.maximum(0, yy2 - yy1)

      overlap = (w * h) / (boxes[idxs[1:], 2] * boxes[idxs[1:], 3])
      idxs = idxs[np.where(overlap < overlapThresh)[0] + 1]

    return boxes[keep].astype(object)

def drawDetections(image_bgr, detections, filename="debug_detections.png"):
    for det in detections:
        x = det["x"]
        y = det["y"]
        w = det["w"]
        h = det["h"]
        label = det["label"]
        score = det["score"]

        # Draw box
        cv2.rectangle(image_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Draw label
        text = f"{label} {score:.2f}"
        cv2.putText(image_bgr, text, (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imwrite(filename, image_bgr)


# play card {slot} at position x, y
def playCard(x, y, slot):
  # cover each slot case
  pyautogui.mouseDown(x=INITIAL_X + 250 + (slot-1) * 150, y=INITIAL_Y + 1280)
  pyautogui.moveTo(x+INITIAL_X, y+INITIAL_Y)
  time.sleep(0.05)
  pyautogui.mouseUp()
  print((pyautogui.position()[0]-INITIAL_X, pyautogui.position()[1] - INITIAL_Y))


#quit()


#have global hand state

try:
  screen_width, screen_height = pyautogui.size()
  print(f"Screen Resolution: {screen_width} x {screen_height}")
  print("Press Ctrl + C to stop.\n")

  oldTime = time.time()

  hand = []

  while True:
    x, y = pyautogui.position()

    x_percent = (x / screen_width) * 100
    y_percent = (y / screen_height) * 100
    
    if (time.time() - oldTime > 1):
      
      cap = screenshot()
      hand = readHand()
      inp = ""
      inp += "Hand: " + str(formatHand(hand)) + "\n" + "Board State:" + str(detect(cap))

      print(inp)
      action = ask(inp)

      print(action)

      for x in action:
        if (hand.get(x["card"]) != None):
          coord = x["position"].split(",")
          playCard(int(coord[0][1:]), int(coord[1][:(len(coord[1])-1)]), hand[x["card"]])
      

      #print(ask())
      oldTime = time.time()

    time.sleep(0.05)

except KeyboardInterrupt:
    print("\nStopped.")




"""OLD PROMPTS"""
  
tempprompt = """
SYSTEM GUIDELINE:
You are a clash royale player. You will be given positional data on the clash royale board with each card, who it belongs to, and the position on the screen. 
The top left corner of the screen is 0, 0, and the bottom right is (400, 700). The bridges are at (110, 350) and (290, 350), the enemy towers are at (110, 150), (290, 150), and your towers are at (110, 550) and (290, 550) for reference. 
Use your knowledge of Clash Royale to make the best decisions. If you think the best choice is to not play a card, return nothing for the position.

Return your output in the following format (DO NOT INCLUDE REASONING):
{"card": "[card name]","position": "[position played at]"}

The sum of your played cards elixir costs cannot exceed your current elixir count.

USER INPUT:
{
  "hand": ["Fireball (4)", "Musketeer (4)", "Cannon (3)", "Log (2)"],
  "elixir": 8,
  "my_units": {
    "Ice Golem": (110, 300),
    "Ice Spirit": (110, 350)
  },
  "enemy_units: {
    "Hog Rider": (290, 350)
  }
  "towers": {
    "my_left": 3052,
    "my_right": 3052,
    "my_king": 5000,
    "enemy_left": 3052,
    "enemy_king": 5000,
    "enemy_right": 3052
  },
  "phase": "1x elixir"
}
"""



#response = client.responses.create(
#    model="gpt-4.1-2025-04-14",
#    input=prompt
#)

#print(response.output_text)



"""
SYSTEM GUIDELINE:
You are a clash royale player. You will be given positional data on the clash royale board with each card, who it belongs to, and the position on the screen. 
The top left corner of the screen is 0, 0, and the bottom right is (400, 700). The bridges are at (110, 350) and (290, 350), the enemy towers are at (110, 150), (290, 150), and your towers are at (110, 550) and (290, 550) for reference. 
Use your knowledge of Clash Royale to make the best decisions. If you think the best choice is to not play a card, return nothing for the position.

Return your output in the following format:
{"card": "[card name]","position": "[position played at]"}

The sum of your played cards elixir costs cannot exceed your current elixir count.

USER INPUT:
{
  "hand": ["Fireball (4)", "Musketeer (4)", "Cannon (3)", "Log (2)"],
  "elixir": 8,
  "my_units": {
    "Ice Golem": (110, 300),
    "Ice Spirit": (110, 350)
  },
  "enemy_units: {
    "Hog Rider": (290, 350)
  }
  "towers": {
    "my_left": 3052,
    "my_right": 3052,
    "my_king": 5000,
    "enemy_left": 3052,
    "enemy_king": 5000,
    "enemy_right": 3052
  },
  "phase": "1x elixir"
}


EXPECTED OUTPUT:
{"card": "Cannon","position": "200, 425"}

"""

"""
USER INPUT:
{
  "hand": ["Skeletons (1)", "Fireball (4)", "Hog Rider (4)", "Log (2)"],
  "elixir": 7,
  "my_units": {
  },
  "enemy_units: {
    "Musketeer": (290, 360)
  }
  "towers": {
    "my_left": 3052,
    "my_right": 3052,
    "my_king": 5000,
    "enemy_left": 3052,
    "enemy_king": 5000,
    "enemy_right": 3052
  },
  "phase": "1x elixir"
}


EXPECTED OUTPUT:
{"card": "Skeletons","position": "290, 360"}



USER INPUT:
{
  "hand": ["Skeletons (1)", "Fireball (4)", "Log (2)", "Ice Spirit (1)"],
  "elixir": 4,
  "my_units": {
  },
  "enemy_units: {
    "Hog Rider": (290, 375)
  }
  "towers": {
    "my_left": 3052,
    "my_right": 3052,
    "my_king": 5000,
    "enemy_left": 3052,
    "enemy_king": 5000,
    "enemy_right": 3052
  },
  "phase": "1x elixir"
}


EXPECTED OUTPUT:
{"card": "Skeletons","position": "300, 450"}
{"card": "Log","position": "300, 450"}
{"card": "Ice Spirit","position": "270, 480"}




USER INPUT:
{
  "hand": ["Ice Golem (2)", "Cannon (3)", "Skeletons (1)", "Hog Rider (4)"],
  "elixir": 5,
  "my_units": {
    "Ice Spirit": (290, 400)
  },
  "enemy_units: {
    "Musketeer": (110, 360),
    "Ice Golem": (110, 380)
  }
  "towers": {
    "my_left": 3052,
    "my_right": 1552,
    "my_king": 5000,
    "enemy_left": 2052,
    "enemy_king": 5000,
    "enemy_right": 3052
  },
  "phase": "1x elixir"
}


EXPECTED OUTPUT:
{"card": "Ice Golem","position": "150, 500"}
{"card": "Skeletons","position": "110, 360"}



USER INPUT:
{
  "hand": ["Ice Golem (2)", "Cannon (3)", "Skeletons (1)", "Hog Rider (4)"],
  "elixir": 6,
  "my_units": {
    "Hog Rider": (290, 250)
  },
  "enemy_units: {
    "Musketeer": (110, 350)
    "Ice Spirit": (110, 370)
  }
  "towers": {
    "my_left": 2517,
    "my_right": 1562,
    "my_king": 5000,
    "enemy_left": 2052,
    "enemy_king": 5000,
    "enemy_right": 152
  },
  "phase": "1x elixir"
}


EXPECTED OUTPUT:
{"card": "Fireball","position": "290, 150"}

"""





#400x700
#110 right from each side
#150 from top/bottom






"""
You are a Clash Royale player.

Your hand with elixer costs:
Fireball (4), Xbow (6), Tesla (4), Log (2)

Your Elixir: 8

Tower HP Format: Left tower, King Tower, Right Tower

Your Tower HP's: 3052, 5000, 3052
Opponent Tower HP's: 3052, 5000, 3052

Game Phase: 1x Elixir

Your board states will be a dictionary with each card, who it belongs to, and the position on the screen.
The top left corner of the screen is 0, 0, and the bottom right is (900, 1600).

Board States:
Opponent: {
    "Hog Rider": (700, 800)
}

You: {
    "Knight": (200, 800)
    "Archer": (200, 850)
}

What is the best play and why?
"""
