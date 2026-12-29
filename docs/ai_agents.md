# Using flow segmentation with AI assistants

You can ask an AI assistant to make the masks for you. It needs to run commands on a computer that has your images. Always look at the overlay images yourself before you use the masks.

## Get the skill

The skill is the folder [skills/flow-segmentation](../skills/flow-segmentation/SKILL.md). It follows the open [Agent Skills](https://agentskills.io/specification) format.

    git clone https://github.com/AliRKhojasteh/Flow_segmentation.git

Run the commands below from the folder where you cloned it. They are for Linux and macOS. On Windows, copy the folder with the File Explorer.

### Codex

For all your projects ([Codex docs](https://learn.chatgpt.com/docs/build-skills)):

    mkdir -p ~/.agents/skills
    cp -r Flow_segmentation/skills/flow-segmentation ~/.agents/skills/

For one repository, copy it to `.agents/skills/` in that repository. In the Codex CLI, type `$` and mention the skill, or just describe your task.

### ChatGPT and other chat assistants

A chat that cannot run `flowseg` on your files can still help you write the commands. Attach [AGENTS.md](../AGENTS.md) and ask your question. Then run the commands yourself. Other coding agents that read `AGENTS.md` can use it directly in this repository.

## Three example prompts for a PIV user

Replace the folder names with your own.

**1. Mask a moving body**

> In the folder `frames` I have a time resolved PIV recording of a moving hand. Mask the hand and arm in every frame for PIVlab. Test one frame first and show me the overlay before you run the sequence.

**2. Correct a mask**

> The overlay of the first frame of `frames` includes the reflection on the wall. Keep the hydrofoil and remove the reflection with extra clicks. Show me the new overlay.

**3. Keep only a structure**

> In `frames` I want vectors only inside the jet. Segment the jet, export OpenPIV masks that keep only the jet, and report the area fraction per frame and all warnings.

## What to check

* The overlay images, not only the message from the assistant.
* The mask polarity in your PIV software. By default the object is masked out.
* Weak contrast, out of focus particles and very thin structures. These can give poor masks.

If you use the masks in a report or publication, please cite the paper shown by `flowseg cite`.

## Do you need an MCP server?

No MCP server is provided. It would mainly help chat apps that have no terminal, and it could keep the model loaded between corrections, but for an agent with a terminal the command line with `--json` already gives the same results in a form it can read.
