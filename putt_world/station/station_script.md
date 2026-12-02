# Putt World station

Open the demo on **Original Gate** and keep the two-slide PDF handy.

1. Take a putt. Pull the ball back and release. A straight shot meets the divider. The target is two putts from the tee.
2. Reset to the tee and choose **Watch one model shot**. The dots are candidate stops. The gold ring marks the chosen prediction before the game rolls the ball. Point out the actual stop and the miss. Watch another shot if someone wants to see it replan.
3. Show slide 1. The left side shows which way the model shoots. The 37 and 5 finishes compare the model and direct aim on the same blocked starts. The action-swap control keeps the photo fixed and changes which action is given to the predictor.
4. Choose **Flipped Gate** and watch a shot. Show slide 2. The original Gate weights are frozen. The model receives images of the new board, with the gap at the bottom. The slide counts come from the full three-model benchmark. The demo runs the seed-0 export.
5. If asked about Pocket, open it under **More courses**. Pocket has its own trained model. On the same 60 test starts, keeping its goal score and replacing its learned predictor with true physics raised finishes from 24 to 60.

**Why two?** A single shot from Gate’s tee would have to bounce off the top and travel farther than the strongest shot can roll. The simulator finds a two-putt route. In the same candidate set, two of the three models pick a two-shot sequence that really goes in.

**What did it train on?** A picture before the random putt, its direction and power, and a picture after it. Reflecting Gate changes the course shown at test time. The browser uses the original encoder's cached representations of images on that board and the same original predictor.

**What does the goal map show?** It colours spots by how good the model thinks they look as places to end a shot. On original Gate, the colour changes at the wall.

**Did different training data help?** On Pocket, nearby examples reduced median landing error at withheld positions from 12.04% to 9.95% of the course width. Ten-shot success gains varied across the three seeds.
