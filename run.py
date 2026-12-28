import subprocess

print("Step 1: Preprocess & Embed & Propagate...")
subprocess.run(["python", "1_preprocess.py"], check=True)

print("Step 2: Construct Contrastive Positives...")
subprocess.run(["python", "2_contrastive.py"], check=True)

print("Step 3: Train & Evaluate (5 Seeds)...")
subprocess.run(["python", "3_model.py"], check=True)

print("All done.")