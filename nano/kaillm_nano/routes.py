"""Count actual top-k assignments, not router probabilities or distinct experts."""
from threading import Lock
from uuid import uuid4

PHASES = ("prefill", "decode")
EXPERTS = 512


def validate_order(order):
    if (not isinstance(order,list) or len(order)!=EXPERTS
            or not all(type(i) is int for i in order)
            or sorted(order)!=list(range(EXPERTS))):
        raise ValueError("expected a permutation of expert IDs 0..511")


def metric(total,cold):
    return {"routes":total, "cold_routes":cold,
            "cold_fraction":cold/total if total else None}


def aggregate(items):
    return metric(sum(x["routes"] for x in items),sum(x["cold_routes"] for x in items))


def summarize(counts,hot):
    layers = {}
    for layer,phases in counts.items():
        parts = {}
        for phase in PHASES:
            row = phases[phase]
            total = sum(row)
            parts[phase] = metric(total,total-sum(row[i] for i in hot[layer]))
        layers[layer] = {**aggregate(parts.values()),**parts,"hot_experts":len(hot[layer])}
    return {**aggregate(layers.values()),"layers":layers,
            **{p:aggregate([x[p] for x in layers.values()]) for p in PHASES}}


class Routes:
    """One histogram per device. Snapshot between complete target forwards."""
    def __init__(self,blocks,placement):
        import torch
        self.lock = Lock()
        self.run_id = uuid4().hex
        self.hot = {str(i):sorted(ids) for i,ids in placement.items()}
        self.buffers = []
        by_device = {}
        for i in placement:
            by_device.setdefault(blocks[i].device,[]).append(i)
        for device,layers in by_device.items():
            counts = torch.zeros((len(layers),2,EXPERTS),device=device,dtype=torch.int64)
            one = torch.ones((),device=device,dtype=torch.int64)
            self.buffers.append((device,layers,counts))
            for row,i in enumerate(layers):
                blocks[i].route_counter = (counts[row,0],counts[row,1],one)

    def snapshot(self):
        import torch
        with self.lock,torch.inference_mode():
            # Worker and API use the same per-device default stream. No readback
            # while routing. Copy only 28 * 2 * 512 int64 values per snapshot.
            copies = []
            for device,layers,counts in self.buffers:
                with torch.cuda.stream(torch.cuda.default_stream(device)):
                    copies.append((layers,counts.cpu()))
        return {str(i):dict(zip(PHASES,pair,strict=True))
                for layers,buf in copies for i,pair in zip(layers,buf.tolist(),strict=True)}

    def health(self):
        return summarize(self.snapshot(),self.hot)
