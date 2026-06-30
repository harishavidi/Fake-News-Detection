# Dataset folder

Download the ISOT Fake and Real News Dataset from Kaggle and place the files here:

- `Fake.csv`
- `True.csv`

Source:
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

After placing the files here, run:

```bash
python src/preprocess.py
```

This will generate `processed.csv` in this same folder, which is used by `src/train.py`.
