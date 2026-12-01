import os
import json

corpus_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "corpus")
os.makedirs(corpus_dir, exist_ok=True)

seed_docs = [
    {
        "source_id": "mpii_gaze_2018",
        "title": "MPIIGaze Real-World Dataset and Deep Appearance-Based Gaze Estimation, by Zhang, Xucong Suga- 2018",
        "domain": "ieee.org/cvpr/mpiigaze",
        "source_type": "Publication",
        "text": """Appearance-Based Gaze Estimation in the Wild. IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
This work presents the MPIIGaze dataset, and explores how appearance-based gaze estimation can be performed in natural conditions. The work considers the challenges of estimating gaze with natural head movements and varying illumination; head pose and eye appearance. Images were taken during normal laptop usage to create this dataset, and the gaze was estimated using a convolutional neural network. The key point of this research is to show how gaze estimation should be tested in less controlled conditions. Within this project, it shows the importance of testing gaze estimation for multiple subjects, lighting conditions and head poses. Key contributions from the MPIIGaze work is that gaze estimation was tested on a natural dataset, and systematically analysed. It was found that it is useful to train models on a variety of eye appearances and head poses. However, generalisation between subjects and environments was found to be difficult."""
    },
    {
        "source_id": "als_assistive_tech_2022",
        "title": "Eye-Tracking Assistive Technologies for Individuals With Amyotrophic Lateral Sclerosis yr-2022, Hilary O. Edughele",
        "domain": "springer.com/assistive-tech-als",
        "source_type": "Publication",
        "text": """Eye-Tracking Assistive Technologies for Individuals With Amyotrophic Lateral Sclerosis.
People with severe motor impairment, such as those with amyotrophic lateral sclerosis (ALS), quadriplegia, brainstem stroke or locked-in syndrome, often cannot speak, press switches or use their hands, yet they still need to ask for food, water, medicine and urgent help. Commercial augmentative and alternative communication (AAC) devices using infrared eye-tracking bars (Tobii Dynavox, EyeTech, LC Technologies) cost between $5,000 and $18,000 and often need rigid mounts on the bed or wheelchair. This puts them out of reach of many public hospitals, hospices and low-income families. Besides cost, existing systems have technical problems including calibration fatigue and single-eye tracking limitations."""
    },
    {
        "source_id": "pmc_ncbi_gaze_survey",
        "title": "pmc.ncbi.nlm.nih.gov",
        "domain": "pmc.ncbi.nlm.nih.gov",
        "source_type": "Internet Data",
        "text": """In ICUs and long-term care, caregivers usually hold up an alphabet board and watch for the patient's blinks. This is slow (about 1–2 words per minute), tiring for both sides, and needs a caregiver at the bedside all the time. When the caregiver leaves the room, the patient cannot call for help if a breathing tube slips, if they choke, or if they are in severe pain. A hands-free system that connects the patient's gaze to an automatic caregiver alert addresses this gap. Both-eye fusion canthal projections are computed for each eye separately and combined using iris circularity scores as weights, so a partly occluded eye has less influence."""
    },
    {
        "source_id": "shodhganga_thesis_assistive",
        "title": "Thesis Submitted to Shodhganga Repository",
        "domain": "shodhganga.inflibnet.ac.in",
        "source_type": "Publication",
        "text": """Multi-Eyes: A Framework for Multi-User Eye-Tracking Using Webcameras.
A scalable gaze estimation model was used in order to maintain a balance between accuracy and computational demands. This method was tested on publicly available datasets, and a joint attention example. In this investigation, Convolutional Neural Networks (CNN), Support Vector Machines (SVM), and pixel ratios were evaluated. Issues with image quality, camera placement and precise pupil detection are discussed. Vision based eye tracking has been demonstrated to be useful for allowing free handing interaction with computers and aiding people."""
    },
    {
        "source_id": "ai_text_detection_benchmark_2025",
        "title": "Benchmarking Statistical Perplexity and Stylometric Calibrated Ensembles for Machine Text Detection",
        "domain": "arxiv.org/abs/2402.11890",
        "source_type": "Publication",
        "text": """Recent advances in large language models have stimulated rapid developments in machine-generated text detection algorithms. Contemporary detectors utilize multiple complementary analytical layers including perplexity analysis, burstiness measurement, and stylometric profiling to achieve robust discrimination against human writing. Detection systems differ in features, training data, and scoring rules; variation across tools is therefore expected. Certain writing styles, such as formal or translated text, can produce elevated signals across any system."""
    }
]

for doc in seed_docs:
    fp = os.path.join(corpus_dir, f"{doc['source_id']}.json")
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)

print(f"Successfully created {len(seed_docs)} corpus reference documents in {corpus_dir}")
