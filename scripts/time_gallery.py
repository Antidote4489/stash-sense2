"""Read-only: time each stage of a gallery scan. Run inside the sidecar container:

    docker exec -i stash-sense2 python - GALLERY_ID < scripts/time_gallery.py
"""
import asyncio
import os
import resource
import sys
import time

import httpx
from usearch.index import Index

from embeddings import FaceEmbeddingGenerator, load_image
from stash_client_unified import StashClientUnified


async def main(gallery_id, count=6):
    url, key = os.environ["STASH_URL"].rstrip("/"), os.environ.get("STASH_API_KEY", "")
    index_path = os.path.join(os.environ.get("DATA_DIR", "./data"), "face_embeddings.usearch")

    t = time.time()
    gallery = await StashClientUnified(url, key).get_gallery_by_id(gallery_id)
    if not gallery or not gallery["images"]:
        sys.exit(f"Gallery {gallery_id} not found or empty")
    images = gallery["images"]
    print(f"gallery query {time.time() - t:.2f}s, {len(images)} images")

    gen = FaceEmbeddingGenerator()
    t = time.time()
    gen.face_analyzer
    print(f"models loaded in {time.time() - t:.1f}s on {gen.device}, {os.cpu_count()} CPUs")
    index = Index(ndim=512, metric="cos")
    index.view(index_path)
    print(f"index {os.path.getsize(index_path) / 1e9:.2f} GB, memory-mapped")

    # From the end of the gallery: the images a timed-out scan is least likely to have reached.
    async with httpx.AsyncClient(timeout=60.0) as client:
        for img in images[-count:]:
            t0 = time.time()
            r = await client.get(img["paths"]["image"], headers={"ApiKey": key} if key else {})
            r.raise_for_status()
            t1 = time.time()
            a = load_image(r.content)
            t2 = time.time()
            faces = gen.detect_faces(a, min_confidence=0.5)
            t3 = time.time()
            f0 = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
            for f in faces:
                index.search(f.embedding, 100)
            t4 = time.time()
            faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt - f0
            print(f"{a.shape[1]}x{a.shape[0]} {len(r.content) / 1e6:.1f}MB | download {t1 - t0:.2f}s | "
                  f"decode {t2 - t1:.2f}s | face models {t3 - t2:.2f}s | "
                  f"index search {t4 - t3:.2f}s ({len(faces)} faces, {faults} disk faults)", flush=True)


asyncio.run(main(sys.argv[1]))
