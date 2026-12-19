"""One persistent compute and one transfer stream per device, single worker."""
from contextlib import contextmanager


class PipelineStreams:
    def __init__(self,devices,cuda):
        self.cuda = cuda
        self.devices = devices
        self.compute = [cuda.Stream(device=d) for d in devices]
        self.copy = [cuda.Stream(device=d) for d in devices]

    @contextmanager
    def window(self):
        # Fence earlier slot resets, prefix restores and decode graph replays.
        callers = [self.cuda.current_stream(d) for d in self.devices]
        for stage,caller in zip(self.compute,callers,strict=True):
            stage.wait_stream(caller)
        try:
            with self.cuda.stream(self.compute[0]), self.cuda.stream(self.compute[1]):
                yield self.transfer
        finally:
            # Release the route lock only after scheduling these dependencies.
            for stage,caller in zip(self.compute,callers,strict=True):
                caller.wait_stream(stage)

    def transfer(self,data):
        src,dst = self.copy
        producer,consumer = self.compute
        # A cross-device copy can insert waits in both directions. Keep
        # those waits off the compute streams, including without direct P2P.
        src.wait_event(producer.record_event())
        with self.cuda.stream(src), self.cuda.stream(dst):
            incoming = data.to(self.devices[1],non_blocking=True)
            data.record_stream(src)
            consumer.wait_event(dst.record_event())
            incoming.record_stream(consumer)
        return incoming
