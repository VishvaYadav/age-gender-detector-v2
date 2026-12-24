# Task 4 – Long hair identification

**Goal:** for people aged **20–30**, long hair → predicted **female** and short hair → predicted **male**, whatever their real gender. Outside that age range, predict the real gender. GUI included.

**Status:** ✅ done (`hair.py`, page `app_pages/task4_long_hair.py`)

## Logic
```
age = base model age
if 20 <= age <= 30:   gender = "Female" if hair is long else "Male"
else:                 gender = base model gender
```
The page shows the age, hair length, final gender, the model's own gender and a sentence explaining which rule applied.

## Measuring hair length (no extra dataset needed)
1. **GrabCut** separates the person from the background, seeded from the detected face (face = definitely person, head + shoulders = probably person).
2. **Hair colour:** pixels above the forehead and beside the temples that are not skin are clustered with KMeans; the **darkest** sizeable cluster is hair (hats, walls and skin are usually lighter). This fixed a hat being mistaken for hair.
3. **Hair mask:** person pixels within a CIELAB distance of 24 from the hair colour and away from skin colour (shown in purple on the page).
4. **Long hair** = hair covers at least 20% of the zones beside the jaw and below the chin, where short hair doesn't reach.

Tested: long hair under a hat → Long; five short-haired men in suits → Short.

## Limitations
The shoulders must be in the photo. A background the same colour as the hair can make short hair look long.
