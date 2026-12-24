# Livekit Twilio Demo

> **Sanitised reference implementation.** This is a public copy of a private client project. Client, product and people names, hosts, keys and all data are replaced with made-up values; no client data, screenshots or source files are included. Git history starts fresh.


The demo assistant uses:

-   Deepgram for Speech-to-text
-   OpenAI for LLM
-   ElevenLabs for Text-to-speech

## Prerequisites

-   Phone number on one of the SIP Trunk providers: Here Twilio

-   A LiveKit server running, we can use the LiveKit [cloud](https://cloud.livekit.io/) or [self host](https://docs.livekit.io/realtime/self-hosting/local/) it.

-   Install LiveKit CLI:

    ```bash
    # on macOS
    brew install livekit-cli

    # on Linux
    curl -sSL https://get.livekit.io/cli | bash

    # on Windows
    winget install LiveKit.LiveKitCLI

    # from source
    git clone github.com/livekit/livekit-cli
    make install
    ```

## Run

### Setup and activate a virtual env:

`python -m venv venv`

`source venv/bin/activate`

### Set environment variables:

```bash
export LIVEKIT_URL=<your LiveKit server URL>
export LIVEKIT_API_KEY=<your API Key>
export LIVEKIT_API_SECRET=<your API Secret>
export DEEPGRAM_API_KEY=<your Deepgram API key>
export OPENAI_API_KEY=<your OpenAI API key>
export ELEVENLABS_API_KEY=<your ElevenLabs API key>
```

### Install requirements:

`pip install -r requirements.txt`

### Run the API + agent worker:

`python main.py start`

## Configure Twilio Trunk:

You need to Configure SIP to bridge phone calls to LiveKit rooms. You can follow the blog here: [Twilio SIP Trunking with LiveKit](https://docs.livekit.io/sip/quickstart/)

-   Once you have the SIP trunk setup, populate `outboundTrunk.json` with your Twilio SIP domain, phone number(s), and auth credentials.

-   After that, create the outbound trunk in LiveKit using the CLI:

    ```bash
    lk sip outbound create outboundTrunk.json
    ```

- After running the above command you will get the `SIPTrunkID`, use that to populate the `sipParticipant.json` file. Use the phone number you want to use to get call from the assistant.

-   Create the SIP participant in LiveKit:

    ```bash
    lk sip participant create sipParticipant.json
    ```
