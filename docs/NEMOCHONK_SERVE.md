# Mistral 5 Nano behind Strata's API server

`strata-nemochonk` runs Mistral 5 Nano 95B-A7B on one to four RTX 3090 cards (see
[engine/src/nemochonk/SM86_FINAL.md](../engine/src/nemochonk/SM86_FINAL.md)). This page serves it with Strata's API
server, so apps can use the OpenAI and Anthropic APIs, with tool calls and thinking. It runs in a container, and the
container can run as a Podman quadlet.

The launch flags are the presets on the
[alesha-pro/Mistral-5-Nano-95B-A7B-Uncensored-Strata](https://huggingface.co/alesha-pro/Mistral-5-Nano-95B-A7B-Uncensored-Strata)
model card (revision `344b001`). The container picks the preset for the number of cards it sees, and it adds the card's
control vector (`--cvec ... --cvec-scale 0.7`) when the pack has it.

## 1. Get the model

```sh
uvx hf download alesha-pro/Mistral-5-Nano-95B-A7B-Uncensored-Strata --local-dir ~/models/mistral-5-nano
```

That is about 63 GB. The weights stay on your disk. The container mounts them and does not copy them.

## 2. Get the image

The [Nemochonk image](../.github/workflows/nemochonk-image.yml) workflow builds it on every push to
`mistral5-nano-sm86` and pushes it to `ghcr.io/<owner>/strata-nemochonk:latest`. A new package on GitHub is private:
log in once with `podman login ghcr.io`, or make the package public in its settings.

To build it yourself, run this in the repository:

```sh
podman build -t ghcr.io/<owner>/strata-nemochonk:latest --build-arg STRATA_COMMIT=$(git rev-parse HEAD) \
  -f tools/docker/Dockerfile.nemochonk --ignorefile tools/docker/Dockerfile.nemochonk.dockerignore .
```

## 3. Run it

```sh
podman run -d --name strata-nano --device nvidia.com/gpu=all -p 127.0.0.1:8080:8080 \
  --ulimit memlock=-1:-1 --shm-size 2g -v ~/models/mistral-5-nano:/models:ro,z -v strata-nano-data:/data \
  -e API_KEY=$(openssl rand -hex 24) ghcr.io/<owner>/strata-nemochonk:latest
podman logs -f strata-nano
```

On one or two cards, the first start makes the routing profile (`/data/hot`): one short trace on card 0, then
`nc_profile.py`. Later starts reuse it. The API is at `http://127.0.0.1:8080/v1`.

| Setting | What it does | Default |
| --- | --- | --- |
| `GPUS` | 1, 2, 3 or 4: which preset | the cards the container sees |
| `CVEC` | the control vector; `off` for the stock model | the pack's `mistral5-nano-cvec-uncensored.ncb` |
| `CVEC_SCALE` | its strength | `0.7` |
| `CTX` | context tokens | `8704` |
| `EXTRA_ARGS` | more engine flags | none |
| `API_KEY` / `NO_API_KEY=1` | the key clients send / serve without one | none |

## 4. As a quadlet

[tools/docker/quadlet/strata-nano.container](../tools/docker/quadlet/strata-nano.container) is the same container as
a rootless systemd service. It starts at login. `podman auto-update` pulls a newly pushed image and restarts the
service, but only while your user's timer is on (the last line below; it is off by default).

```sh
openssl rand -hex 24 | podman secret create strata-nano-key -
cp tools/docker/quadlet/strata-nano.container ~/.config/containers/systemd/
systemctl --user daemon-reload
systemctl --user start strata-nano
journalctl --user -u strata-nano -f
systemctl --user enable --now podman-auto-update.timer
```

To keep it running after you log out, run `loginctl enable-linger $USER`. To read the key, run
`podman secret inspect --showsecret strata-nano-key`.

## Limits

- One request at a time. A prompt that extends the last one (a chat's next turn) reads only the new tail; any
  other prompt is read from the start.
- No logprobs and no logit bias. A request that asks for them gets a 400 with the reason.
- The chat template, `terminal/serve/nemochonk_chat_template.jinja`, is the one the Strata app downloads with its
  NemoChonk pack (`tokenizer/chat_template.jinja`). Its reasoning effort is `high` unless a request asks for
  `low`, `medium` or `none`, so replies think longer than the engine's own `--chat` default of `low`.
- The presets assume the cards are otherwise empty. If a desktop or another program uses a card, the engine stops with
  `available on GPU 0: N` and the service starts again in a loop. Set the slot count it reports:
  `Environment="EXTRA_ARGS=--fixed-slots N"` in the quadlet (measured here: 415 on a 3090 that also holds the desktop,
  Sunshine and Selkies, about 1.3 GB). The first start runs the profile trace on the card with the most free memory.
- One or two cards keep part of the model in RAM (about 59 GiB of weights in all). The machine needs enough RAM
  besides what the cards hold.
