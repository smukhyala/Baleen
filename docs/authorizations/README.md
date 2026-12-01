# Authorizations for automated play (spec §2.10)

Automated requests to the live game need the game operator's written permission. This folder
holds that permission, and nothing automated runs until a file for it exists here.

**Status (2026-12-01):** no permission yet, and no request sent. A draft request is in
`request_draft.md`, addressed to `business@krillion.io` (partnerships, per the FAQ). The user will decide later
whether to send it. Both real-game tests are paused until then.

## What a permission file holds

Name it `<date received>_krillion.md`. It contains:

1. **The operator's reply, verbatim:** the sender address, the date, and the full text. Paste it; do
   not summarize it.
2. **The request it answers**, verbatim. A "yes" only covers what was asked.
3. **The scope, as stated by the operator.** If the reply doesn't set a point, the defaults in spec
   §2.10 apply:
   - which dives (archive only, or also the daily puzzle);
   - request rate and total volume;
   - which account;
   - any hours or other limits.
4. **A commit made before the first automated request**, so the git history shows the permission
   came first.

If the operator later withdraws or narrows the permission, add their message as a new file and
stop at once.

## Why it is needed

- krillion.io has no terms-of-service page (`/terms` returned 404 on 2026-12-01).
- Its `robots.txt` says `User-Agent: *` / `Disallow: /api/`, and the game is played through `/api/`.
- Its privacy policy says IP addresses are used "for rate limiting — stopping scripted abuse".
- Archived dives need a purchased unlock, so a script would act under the user's account.
