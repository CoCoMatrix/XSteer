# Zero-WAM training core

This copy includes the shared model and trainer needed by the five benchmark adapters.
The upstream team notices and Apache license are preserved. The archive uses
portable paths, normalizes a punctuation mark and references msgpack-numpy by package name.
The empty text embedding is an external asset. Each adapter patches only a temporary
copy of the trainer. See the archive root for the five training entry points.
