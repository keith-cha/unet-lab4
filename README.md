# Lab 4: U-Net Segmentation
**Keith Chatodza | Student ID: 56910**

| Model | Test Dice | Test IoU | Pixel accuracy |
|---|---|---|---|
| Pedestrian | 0.766 | 0.637 | 0.922 |
| Ultrasound (liver) | 0.883 | 0.801 | 0.963 |

Run locally: `pip install -r requirements.txt`, then `streamlit run app.py`.

Data: Penn-Fudan Pedestrian Database; Xu et al. (2022), Annotated Ultrasound Liver images,
https://doi.org/10.5281/zenodo.7272660 (CC BY 4.0; images resized, masks drawn from the outlines).
