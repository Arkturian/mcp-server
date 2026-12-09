"""newsletter-api tools: templates, campaign drafts, preview, test sends, staging.

Owner: Newsletter agent (newsletter-api, Stufe 1 of Post #5883).

The caller's agent JWT is forwarded. newsletter-api admits an agent only for
the tenants its auth-api right names (``newsletter:mandant:<slug>``) and never
lets an agent send for real, approve imports, fill the test list or read
contacts. Those steps stay with a logged-in human in newsletter-admin.
"""

import json
from typing import Any, Awaitable, Callable, Dict, List, Optional
from urllib.parse import quote

Transport = Callable[..., Awaitable[Any]]
# upload(path, storage_id=…, data=…): fetch a Storage file for the caller and
# post it as multipart "file" to newsletter-api (server.py).
Upload = Callable[..., Awaitable[Any]]

API = "/api/v1/admin"

LIMITS = (
    "Agenten bearbeiten nur Vorlagen und Entwürfe ihrer freigegebenen Mandanten. "
    "Echter Versand, Import-Freigabe, Testliste und Kontaktdaten bleiben beim "
    "Menschen (newsletter.arkturian.com); die API antwortet dort mit 403."
)

TEMPLATE_RULES = (
    "Jinja mit StrictUndefined und Autoescape: optionale Felder über `.get()` "
    "lesen, `|safe` nur auf HTML-Felder aus dem Kontext, nie auf `subscriber.*`. "
    "Text- und HTML-Fassung müssen `{{ unsubscribe_url }}` enthalten. Verfügbar "
    "sind der Kampagnen-Kontext, `subscriber.email|first_name|language`, "
    "`unsubscribe_url` und `website_url`."
)


VARIANT_RULES = (
    "Jede Adresse bekommt genau eine Variante: die eingeschaltete mit dem "
    "kleinsten `rank`, deren `tags_any` einen Tag der Adresse trifft; eine "
    "Variante ohne `tags_any` fängt alle übrigen. `key` klein mit Bindestrichen, "
    "key und rank eindeutig (sonst 422). Der Kontext je Variante ist "
    "Ausgabe-Kontext + Varianten-Kontext + `audience` = key."
)


def _seg(value: str) -> str:
    return quote(str(value), safe="")


def _drop_none(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


IMPORT_RULES = (
    "Die Liste wird nur vorbereitet; übernehmen kann nur ein angemeldeter Mensch "
    "in der Newsletter-Verwaltung. Du siehst nur Zählwerte, nie Adressen. Zeilen "
    "ohne Einwilligung bekommen mit `ohne_einwilligung=\"ohne_versand\"` nie eine "
    "Mail; mit \"abmelden\" (Export eines Vorsystems) bleiben sie abgemeldet."
)


def register_newsletter_tools(
    mcp, transport: Transport, upload: Optional[Upload] = None
) -> None:
    """Register the newsletter tools on ``mcp``; ``transport(method, path, **kw)``."""

    @mcp.tool(
        name="tenants_list",
        description=f"""Mandanten, die du bearbeiten darfst, mit Listen und Vorlagen.

        {LIMITS}""",
    )
    async def tenants_list() -> Any:
        return await transport("GET", f"{API}/tenants")

    @mcp.tool(
        name="templates_list",
        description="Vorlagen eines Mandanten (slug, name, updated_at).",
    )
    async def templates_list(tenant: str) -> Any:
        return await transport("GET", f"{API}/tenants/{_seg(tenant)}/templates")

    @mcp.tool(
        name="template_get",
        description="Eine Vorlage mit Betreff-, Text- und HTML-Quelltext.",
    )
    async def template_get(tenant: str, slug: str) -> Any:
        return await transport(
            "GET", f"{API}/tenants/{_seg(tenant)}/templates/{_seg(slug)}"
        )

    @mcp.tool(
        name="templates_upsert",
        description=f"""Vorlage anlegen oder ersetzen (PUT, Schlüssel = slug).

        {TEMPLATE_RULES}
        Syntaxfehler → 422. Wird die Vorlage gerade von einer Kampagne im
        Versand benutzt → 409. Antwort enthält `created` (neu oder ersetzt).""",
    )
    async def templates_upsert(
        tenant: str,
        slug: str,
        name: str,
        subject_template: str,
        text_template: str,
        html_template: str,
    ) -> Any:
        return await transport(
            "PUT",
            f"{API}/tenants/{_seg(tenant)}/templates/{_seg(slug)}",
            json_body={
                "name": name,
                "subject_template": subject_template,
                "text_template": text_template,
                "html_template": html_template,
            },
        )

    @mcp.tool(
        name="template_preview",
        description="""Vorlage mit einem freien Kontext rendern, ohne etwas zu speichern.

        `first_name` leer ("") oder null prüft die neutrale Anrede.
        Liefert {subject, text, html} genau wie beim Versand. Fehlt ein Feld,
        das die Vorlage braucht → 422 mit dem Namen.""",
    )
    async def template_preview(
        tenant: str,
        slug: str,
        context: Dict[str, Any],
        first_name: Optional[str] = "",
    ) -> Any:
        return await transport(
            "POST",
            f"{API}/tenants/{_seg(tenant)}/templates/{_seg(slug)}/preview",
            json_body={"context": context, "first_name": first_name},
        )

    @mcp.tool(
        name="campaigns_list",
        description="""Letzte 20 Kampagnen eines Mandanten mit Status, dazu Zähler.

        Status: draft, on_hold (gegen Versand gesperrt), queued, sending, sent,
        completed_with_errors. Kontakte selbst siehst du nicht, nur Zahlen.""",
    )
    async def campaigns_list(tenant: str) -> Any:
        return await transport("GET", f"{API}/tenants/{_seg(tenant)}/overview")

    @mcp.tool(
        name="campaign_get",
        description="Eine Kampagne mit Kontext, Vorlage und Zustellungen je Status.",
    )
    async def campaign_get(campaign_id: str) -> Any:
        return await transport("GET", f"{API}/campaigns/{_seg(campaign_id)}")

    @mcp.tool(
        name="campaign_create",
        description="""Kampagne als Entwurf anlegen. Es wird nichts versendet.

        `slug` klein, Ziffern und Bindestriche, je Liste eindeutig (sonst 409).
        `context` liefert die Felder der Vorlage.""",
    )
    async def campaign_create(
        tenant: str,
        list_slug: str,
        template_slug: str,
        slug: str,
        name: str,
        context: Dict[str, Any],
    ) -> Any:
        return await transport(
            "POST",
            f"{API}/tenants/{_seg(tenant)}/campaigns",
            json_body={
                "list_slug": list_slug,
                "template_slug": template_slug,
                "slug": slug,
                "name": name,
                "context": context,
            },
        )

    @mcp.tool(
        name="campaign_update",
        description="""Entwurf ändern (Name, Kontext, Vorlage). Nur draft/on_hold, sonst 409.

        `context` ersetzt den ganzen Kontext, er wird nicht gemischt.""",
    )
    async def campaign_update(
        campaign_id: str,
        name: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        template_slug: Optional[str] = None,
    ) -> Any:
        return await transport(
            "PATCH",
            f"{API}/campaigns/{_seg(campaign_id)}",
            json_body=_drop_none(
                {"name": name, "context": context, "template_slug": template_slug}
            ),
        )

    @mcp.tool(
        name="campaign_duplicate",
        description="Kampagne als neuen Entwurf kopieren (Vorlage und Kontext).",
    )
    async def campaign_duplicate(
        campaign_id: str, slug: str, name: Optional[str] = None
    ) -> Any:
        return await transport(
            "POST",
            f"{API}/campaigns/{_seg(campaign_id)}/duplicate",
            json_body=_drop_none({"slug": slug, "name": name}),
        )

    @mcp.tool(
        name="campaign_delete",
        description="Entwurf löschen. Nur draft/on_hold ohne Zustellungen, sonst 409.",
    )
    async def campaign_delete(campaign_id: str) -> Any:
        return await transport("DELETE", f"{API}/campaigns/{_seg(campaign_id)}")

    @mcp.tool(
        name="campaign_hold",
        description="""Entwurf gegen Versand sperren (Status on_hold).

        Aufheben kann nur ein angemeldeter Mensch auf newsletter.arkturian.com.""",
    )
    async def campaign_hold(campaign_id: str) -> Any:
        return await transport("POST", f"{API}/campaigns/{_seg(campaign_id)}/hold")

    @mcp.tool(
        name="campaign_preview",
        description="""Kampagne so rendern, wie sie beim Versand rausginge.

        `first_name` "" oder null = neutrale Anrede. `context` wird nur für diese
        Vorschau über den gespeicherten gelegt. Liefert {subject, text, html}.""",
    )
    async def campaign_preview(
        campaign_id: str,
        first_name: Optional[str] = "",
        context: Optional[Dict[str, Any]] = None,
    ) -> Any:
        return await transport(
            "POST",
            f"{API}/campaigns/{_seg(campaign_id)}/preview",
            json_body=_drop_none({"context": context}) | {"first_name": first_name},
        )

    @mcp.tool(
        name="campaign_test_send",
        description="""Testmail an die Testliste des Mandanten, Betreff mit „[Test]“.

        Die Testliste pflegt nur ein Mensch; ist sie leer → 409. Echte Kontakte
        bekommen dabei nichts. Antwort: sent, failed und Ergebnis je Adresse.""",
    )
    async def campaign_test_send(campaign_id: str) -> Any:
        return await transport(
            "POST", f"{API}/campaigns/{_seg(campaign_id)}/test-send", json_body={}
        )

    @mcp.tool(
        name="tags_counts",
        description="Bestätigte Kontakte je Tag einer Liste (nur Zahlen), dazu ohne Tag.",
    )
    async def tags_counts(tenant: str, list_slug: str = "updates") -> Any:
        return await transport(
            "GET", f"{API}/tenants/{_seg(tenant)}/lists/{_seg(list_slug)}/tags"
        )

    @mcp.tool(name="editions_list", description="Ausgaben eines Mandanten mit Status.")
    async def editions_list(tenant: str) -> Any:
        return await transport("GET", f"{API}/tenants/{_seg(tenant)}/editions")

    @mcp.tool(
        name="edition_get",
        description="Eine Ausgabe mit Kontext, Varianten (key, rank, tags_any, context, "
        "enabled, campaign_id) und Zustellungen.",
    )
    async def edition_get(edition_id: str) -> Any:
        return await transport("GET", f"{API}/editions/{_seg(edition_id)}")

    @mcp.tool(
        name="editions_create",
        description=f"""Ausgabe mit Varianten als Entwurf anlegen. Es wird nichts versendet.

        {VARIANT_RULES}
        `variants`: Liste von {{key, rank, tags_any?, context?, enabled?}}.
        `slug` je Liste eindeutig (sonst 409).""",
    )
    async def editions_create(
        tenant: str,
        list_slug: str,
        template_slug: str,
        slug: str,
        name: str,
        context: Dict[str, Any],
        variants: List[Dict[str, Any]],
    ) -> Any:
        return await transport(
            "POST",
            f"{API}/tenants/{_seg(tenant)}/editions",
            json_body={
                "list_slug": list_slug,
                "template_slug": template_slug,
                "slug": slug,
                "name": name,
                "context": context,
                "variants": variants,
            },
        )

    @mcp.tool(
        name="edition_update",
        description=f"""Entwurf einer Ausgabe ändern. Nur draft/on_hold, sonst 409.

        `context` ersetzt den Ausgabe-Kontext ganz. `variants` ersetzt die ganze
        Variantenliste: Fehlende Varianten werden gelöscht, neue angelegt.
        {VARIANT_RULES}""",
    )
    async def edition_update(
        edition_id: str,
        name: Optional[str] = None,
        template_slug: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        variants: Optional[List[Dict[str, Any]]] = None,
    ) -> Any:
        return await transport(
            "PATCH",
            f"{API}/editions/{_seg(edition_id)}",
            json_body=_drop_none({
                "name": name, "template_slug": template_slug,
                "context": context, "variants": variants,
            }),
        )

    @mcp.tool(name="edition_delete", description="Entwurf einer Ausgabe samt Varianten löschen.")
    async def edition_delete(edition_id: str) -> Any:
        return await transport("DELETE", f"{API}/editions/{_seg(edition_id)}")

    @mcp.tool(
        name="edition_hold",
        description="Ausgabe gegen Versand sperren. Aufheben kann nur ein angemeldeter Mensch.",
    )
    async def edition_hold(edition_id: str) -> Any:
        return await transport("POST", f"{API}/editions/{_seg(edition_id)}/hold")

    @mcp.tool(
        name="edition_audience",
        description="Wie viele bestätigte Kontakte welche Variante bekämen (nur Zahlen), "
        "dazu `without_variant` (keine Variante passt).",
    )
    async def edition_audience(edition_id: str) -> Any:
        return await transport("GET", f"{API}/editions/{_seg(edition_id)}/audience")

    @mcp.tool(
        name="edition_preview",
        description="""Eine Variante so rendern, wie sie beim Versand rausginge.

        `first_name` "" oder null = neutrale Anrede. Liefert {subject, text, html}.""",
    )
    async def edition_preview(
        edition_id: str, variant: str, first_name: Optional[str] = ""
    ) -> Any:
        return await transport(
            "POST",
            f"{API}/editions/{_seg(edition_id)}/preview",
            json_body={"variant": variant, "first_name": first_name},
        )

    @mcp.tool(
        name="edition_test_send",
        description="""Testmails an die Testliste, je Variante eine („[Test]“ im Betreff).

        Ohne `variants` alle eingeschalteten. Echte Kontakte bekommen nichts.""",
    )
    async def edition_test_send(
        edition_id: str, variants: Optional[List[str]] = None
    ) -> Any:
        return await transport(
            "POST",
            f"{API}/editions/{_seg(edition_id)}/test-send",
            json_body=_drop_none({"variants": variants}),
        )

    @mcp.tool(
        name="mail_usage",
        description="""Versendete Mails je Monat (Wien) und Art: campaign, confirmation, test.

        `since` inklusive, `until` exklusiv, ISO-8601.""",
    )
    async def mail_usage(
        tenant: str, since: Optional[str] = None, until: Optional[str] = None
    ) -> Any:
        return await transport(
            "GET",
            f"{API}/tenants/{_seg(tenant)}/mail-usage",
            params=_drop_none({"since": since, "until": until}) or None,
        )

    @mcp.tool(
        name="import_status",
        description=f"""Stand eines Imports: staged, applied oder discarded, mit Zählwerten.

        {IMPORT_RULES}""",
    )
    async def import_status(import_id: str) -> Any:
        return await transport("GET", f"{API}/imports/{_seg(import_id)}")

    if upload is None:
        return

    @mcp.tool(
        name="import_stage",
        description=f"""Kontaktliste (.xlsx oder CSV) aus dem Storage vorbereiten.

        `storage_id`: die Datei im Storage, die du lesen darfst. Spalten-Zuordnung:
        `email_column` (Pflicht), `name_column`, `first_name_column`,
        `subscribed_column` (Einwilligung: ja/x/1/true bzw. nein/leer),
        `consent_date_column` mit `consent_date_format` (strftime, z. B. "%d.%m.%Y"),
        `consent_source` (Pflicht: woher die Einwilligung stammt, steht als Nachweis
        beim Empfänger), `source_reference` (woher die Datei kam).
        Antwort: Import-Id und Zählwerte (to_activate, without_consent,
        invalid_email, duplicate_in_file, already_on_list, date_unparsed).

        {IMPORT_RULES}""",
    )
    async def import_stage(
        tenant: str,
        list_slug: str,
        storage_id: int,
        email_column: str,
        consent_source: str,
        source_reference: str,
        subscribed_column: Optional[str] = None,
        name_column: Optional[str] = None,
        first_name_column: Optional[str] = None,
        consent_date_column: Optional[str] = None,
        consent_date_format: str = "%d.%m.%Y",
        ohne_einwilligung: str = "ohne_versand",
    ) -> Any:
        spec = _drop_none(
            {
                "email_column": email_column,
                "name_column": name_column,
                "first_name_column": first_name_column,
                "subscribed_column": subscribed_column,
                "consent_date_column": consent_date_column,
                "consent_date_format": consent_date_format,
                "consent_source": consent_source,
                "ohne_einwilligung": ohne_einwilligung,
            }
        )
        # name_column defaults to "Name" in the API; send null when not given.
        spec.setdefault("name_column", None)
        return await upload(
            f"{API}/tenants/{_seg(tenant)}/lists/{_seg(list_slug)}/imports/stage",
            storage_id=storage_id,
            data={
                "spec": json.dumps(spec, ensure_ascii=False),
                "source_reference": source_reference,
                "source_asset_id": str(storage_id),
            },
        )
