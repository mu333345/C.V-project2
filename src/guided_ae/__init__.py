"""Guided reconstruct-and-compare autoencoder (Part 1 extension, v2).

Stage 1 localises candidates with patch-feature similarity against a memory
bank of normal patches; stage 2 reconstructs only those windows at the pixel
level and compares.
"""
