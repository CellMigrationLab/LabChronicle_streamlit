# Instructions for coding agents

The web app that shows and searches a LabChronicle database. It only reads. Start with [README.md](README.md).

## Where each fact lives

- The policies of the database decide which fields exist. The app does not read them: `DESKTOP_CONFIG` in `app.py` is a second
  list, and a field that is missing there is not shown. `temp_mobile_config` chooses the columns for a phone.
- Whether to read the policies instead, or to stop the app, is [not decided](https://github.com/CellMigrationLab/LabChronicle_streamlit/issues/1).
  Ask before you build more on this list.
- `src/streamlit_pandas.py` comes from another project. Keep the line that says so.

## Private and public

This repository is public. Never add a token, a password or a record of a real lab, also not in a picture or an example.

- A visitor types the address of a database on GitHub and, if it is private, a token. The app copies the database to a
  temporary folder on the server. There is no stored token and no default database: keep it so.
- Show records only to the visitor who loaded them, and never log them. Never log or show an error text from Git: it can hold
  the token.
- `st.cache_data` is shared by all visitors. The folder of the visitor must stay one of the arguments of `load_dataset`.
- The checksum of an experiment and the serial numbers of a drive are left out on purpose.

## Before you say it is done

There are no automatic tests.

```bash
pip install -r requirements.txt
streamlit run app.py
```

To try it without GitHub, use `AppTest` from `streamlit.testing.v1` and set `session_state["repo_path"]` to the `Path` of a
folder with invented records. Include a record without its optional fields. Say what you tried and what you could not.
Work on a branch and open a pull request.

## Independent review

Before a change to code, checks, Actions, schemas, licences or what becomes public is merged, an agent
that did not write it reviews it. Start one without this conversation, or ask the owner to. Give it the
number of the pull request, and say what is unfinished on purpose. A corrected typo or an ordinary new
record does not need this.

If you are the reviewer:

- Follow this section as it is on `main`. Change nothing on GitHub; work in your own new copy.
- Read the change before you run it. If it comes from a stranger, run it only where there are no
  passwords or private files. Use invented data, and keep private details out of the report.
- Check that each claim in the description is true, and that the pull request points at `main`.
- Run the checks and builds on `main` and on the change, without steps that publish or write issues.
  Compare the results: the description must explain every difference.
- Try to break it: files that passed before, things people really do, mistakes, and tests that cannot fail.
- Look for private information that becomes public, permissions that are too wide, owners or licences
  that nothing confirms, and other places that need the same change.
- Report first in two plain sentences: is it safe, and what must the owner decide? Then the verdict
  (merge, merge after corrections, or do not merge) and the commit, and the problems, the most serious
  first: where, how you showed it, what happens because of it, and the smallest correction. Say what you
  only suspect and what you could not check. No remarks about style.

If you wrote the change, check each finding before you correct it; a reviewer can be wrong. Tell the owner
which ones you did not follow and why. Do not merge unless the owner asked you to.
