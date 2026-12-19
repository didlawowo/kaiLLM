"""Per-chunk expert reuse. Logical payload is distinct from PCIe transactions."""
import numpy as np


class Chunk:
    def __init__(self,batch,width,context):
        self.batch = batch
        self.width = width
        self.context = context
        self.samples = {}
        self.copies = []

    def observe(self,experts,ids):
        self.samples.setdefault(ids.device,[]).append((experts,ids.reshape(-1)))

    def flush(self,device):
        import torch
        samples = self.samples.pop(device,[])
        if not samples:
            return
        modules,rows = zip(*samples)
        ids = torch.stack(rows)
        counts = torch.zeros((len(rows),512),device=device,dtype=torch.int32)
        counts.scatter_add_(1,ids,torch.ones_like(ids,dtype=torch.int32))
        host = torch.empty_like(counts,device="cpu",pin_memory=True)
        host.copy_(counts,non_blocking=True)
        # A later event on this stream gates all host reads.
        self.copies.append((modules,host))

    def result(self,ms):
        layers = {}
        for modules,host in self.copies:
            for expert,row in zip(modules,host.numpy(),strict=True):
                counts = row[expert.cold_ids]
                unique = int(np.count_nonzero(counts))
                layers[str(expert.layer)] = dict(cold_routes=int(counts.sum()),
                    unique_cold=unique,uva_payload_bytes=unique*expert.bytes_per_expert)
        return dict(batch=self.batch,width=self.width,tokens=self.batch*self.width,
                    context=self.context,ms=ms,layers=layers)


def summary(rows,window,pending):
    report = dict(enabled=bool(window),window=window,chunks=len(rows),pending=pending)
    if not rows:
        return report
    def means(items):
        return {k:sum(item[k] for item in items)/len(items) for k in items[0]}
    layers = {k:means([r["layers"][k] for r in rows]) for k in rows[0]["layers"]}
    ms = means([r["ms"] for r in rows])
    tokens = sum(r["tokens"] for r in rows)
    series = []
    for row in rows:
        layer_values = row["layers"].values()
        series.append(dict(context=row["context"],tokens=row["tokens"],batch=row["batch"],
                           width=row["width"],step_ms=row["ms"]["step"],
                           cold_routes=sum(v["cold_routes"] for v in layer_values),
                           unique_cold=sum(v["unique_cold"] for v in layer_values),
                           uva_payload_bytes=sum(v["uva_payload_bytes"] for v in layer_values)))
    return dict(report,tokens=tokens,mean_ms=ms,mean_tokens=tokens/len(rows),series=series,
                tokens_per_second=1000*tokens/(len(rows)*ms["step"]) if ms["step"] else None,
                mean_per_chunk={k:sum(v[k] for v in layers.values()) for k in
                                ("cold_routes","unique_cold","uva_payload_bytes")},
                layers=layers,last=rows[-1])
