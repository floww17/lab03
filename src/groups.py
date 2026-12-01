import re

JUNK = {"", "image", "img", "2008", "2009"}

def group_of(fname):
    stem = fname.split(".rf.")[0]
    n = re.sub(r"_(jpg|png|jpeg)$", "", stem, flags=re.I)
    n = re.sub(r"[-_]?\d+$", "", n).lower()
    n = re.sub(r"_(mov|mp4)$", "", n)
    return stem if n in JUNK else n