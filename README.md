# Urban Growth and Forest Loss Tracker
**[Try the live app](https://urban-growth-tracker-xyknbbi7j9y8u5l3y9zqhh.streamlit.app)** (it may take a few minutes to wake up)

Type a place, and this app downloads satellite images from several years, labels the land with a fine-tuned ResNet-18, and shows where and when forest or farmland became built-up.

![Built-up area over time in Greater Noida, India](docs/timeline.png)

## What it does

- **Finds the images itself.** Enter a place name or coordinates. The app gets Sentinel-2 images from Copernicus for the same month of each year.
- **Picks clear days.** It scores every satellite pass for cloud and haze, then averages the model's scores over up to three of the clearest days.
- **Shows change over time.** A yearly chart, a map of when each tile became built-up, and a comparison of any two years.
- **Explains itself.** Grad-CAM shows which part of a tile led to its label.
- **Warns about doubtful years**, such as a hazy image or a sudden fall in built-up area.

## How it works

```
Place name -> coordinates -> Sentinel-2 images for each year
    -> choose the clearest days -> cut into 64 x 64 tiles
    -> ResNet-18 labels each tile -> average over days -> compare years
```

The model learns the 10 EuroSAT classes. The app merges them into five groups (forest, farmland, other vegetation, built-up and water), so mixing up two crop types does not look like change.

## Results

Tested on 4,050 EuroSAT images that were not used for training.

| Model | Clear images | With artificial haze |
|---|---|---|
| Small CNN, trained from scratch | 95.09% | not tested |
| ResNet-18, fine-tuned | 98.10% | 89.58% |
| **ResNet-18, haze-trained** | **98.62%** | **98.47%** |

![Confusion matrix of the first ResNet-18](confusion_matrix.png)

*Confusion matrix of the first ResNet-18, before haze training.*

### The haze problem

The first model scored 98% on the test set but failed on real winter images of Greater Noida, near Delhi: it labelled hazy fields as water. I fixed this in two ways:

1. **Better images:** choose the clearest days and average them.
2. **Better training:** add synthetic haze to half of the training images, using `hazy = clear * t + airlight * (1 - t)`.

On the same real images of Greater Noida, haze training cut the average share of tiles labelled water from 7.4% to 4.3%. On the test set with artificial haze, land wrongly called water fell from 8.99% to 0.31%.

![Tiles that changed to built-up](docs/changes.png)

![Grad-CAM for one tile](docs/gradcam.png)

*Grad-CAM on a mixed tile. It already had some buildings in the first image, which shows why changes in mixed tiles need checking.*

## Limits

- **Accuracy in India has not been measured.** The scores above are for EuroSAT, which covers Europe only.
- **The two ResNet models disagree on how much is built-up.** In Greater Noida, the haze-trained model shows about 9 to 13 points more. Both show growth from 2020 to 2025.
- **Tiles are large.** Each covers about 640 x 640 m and gets one label, so mixed tiles can switch label between images.
- **EuroSAT was split at random**, so nearby places may appear in both training and test data. This can make test scores look better than they would be in a new region.
- Results are a first look at where to check, not proof of land-use change.

## Run it

Needs Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Add a free Copernicus key.** Create an OAuth client in the [Copernicus dashboard](https://shapps.dataspace.copernicus.eu/dashboard/#/account/settings), then:

```bash
mkdir -p .streamlit
cp secrets.example.toml .streamlit/secrets.toml     # put your two values in this file
streamlit run app.py
```

Without a key, you can still upload your own images.

**To train the models again**, run `notebooks/train.ipynb`, then `notebooks/train_haze.ipynb`. EuroSAT downloads automatically.

## Files

```
app.py                      the Streamlit app
src/fetch.py                finds places, downloads images, scores cloud and haze
src/predict.py              cuts images into tiles, labels them, averages days
src/change.py               compares two years
src/timeline.py             follows a place through several years
src/gradcam.py              explains a label
src/make_demo.py            builds a practice image pair with a known answer
notebooks/train.ipynb       CNN and ResNet-18 training
notebooks/train_haze.ipynb  haze training
models/                     trained weights
```

Built with PyTorch, Streamlit, Altair and the Copernicus Sentinel Hub APIs.

## Credits

- **EuroSAT:** Helber, Bischke, Dengel and Borth, *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*, IEEE JSTARS, 2019. [Dataset](https://github.com/phelber/EuroSAT)
- **Satellite images:** contains modified Copernicus Sentinel data, 2020-2026.
- **Place search:** OpenStreetMap contributors, through [Nominatim](https://operations.osmfoundation.org/policies/nominatim/). It allows at most one request per second for the whole app and no bulk searches.
