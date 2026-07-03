import os

BASE_PATH = r"C:\Users\doruk\Desktop\SesProjesi\data"
PROTOCOL = os.path.join(
    BASE_PATH,
    "ASVspoof2019_LA_cm_protocols",
    "ASVspoof2019.LA.cm.train.trn.txt"
)

bonafide = 0
spoof = 0

with open(PROTOCOL, "r") as f:
    for line in f:
        label = line.strip().split()[-1]
        if label == "bonafide":
            bonafide += 1
        else:
            spoof += 1

print(f"Bonafide (gerçek) : {bonafide}")
print(f"Spoof    (sahte)  : {spoof}")
print(f"Toplam            : {bonafide + spoof}")
print(f"Spoof oranı       : %{100*spoof/(bonafide+spoof):.1f}")
