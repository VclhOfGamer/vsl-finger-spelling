# vsl-finger-spelling

A ReactJS website about American Sign Language detection and translate them into Vietnamese
The data were used in this projet is the dataset Google - American Sign Language Fingerspelling Recognition(160gb) on kaggle
How to use this repo:
1. Training model detection:
- Install some necessary library if your kaggle version is different such as mediapipe or tensorflow
- Open data-preparation-fs.ipynb and add data from kaggle to input to create folds for training
- Using data were created and training in file fingerspellingtrain.ipynb to get model.tlite output. In case you don't want to waste time for training, I have placed the model output in the backend folder
2. Deploy and demo:
- Install some necessary library: flask, tensorflow, opencv, mediapipe and React + Vite.
- Start the website and testing

Description about file in backend:
- api.py: using redirect web
- detector.py: using model and return the sign language
- charactor_to_prediction_index.json: character in american sign language exist in model
