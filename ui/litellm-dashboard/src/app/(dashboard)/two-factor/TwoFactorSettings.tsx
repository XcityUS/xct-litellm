"use client";

import {
  disableTwoFactor,
  enableTwoFactor,
  getTwoFactorStatus,
  startTwoFactorSetup,
  TwoFactorStatus,
} from "@/components/networking";
import { Alert, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { CircleAlert, ShieldCheck } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

interface Props {
  accessToken: string | null;
}

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));

export default function TwoFactorSettings({ accessToken }: Props) {
  const [status, setStatus] = useState<TwoFactorStatus | null>(null);
  const [setup, setSetup] = useState<{ secret: string; otpauth_uri: string } | null>(null);
  const [code, setCode] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(async () => {
    if (!accessToken) return;
    try {
      setStatus(await getTwoFactorStatus(accessToken));
    } catch (e) {
      setError(errorText(e));
    }
  }, [accessToken]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const run = async (fn: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      await fn();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };

  const onStart = () =>
    run(async () => {
      if (!accessToken) return;
      setSetup(await startTwoFactorSetup(accessToken));
      setCode("");
    });

  const onEnable = () =>
    run(async () => {
      if (!accessToken) return;
      await enableTwoFactor(accessToken, code.trim());
      setSetup(null);
      setCode("");
      setNotice("Two-factor authentication is on. You will need a code from your app at every login.");
      await refresh();
    });

  const onDisable = () =>
    run(async () => {
      if (!accessToken) return;
      await disableTwoFactor(accessToken, code.trim());
      setCode("");
      setNotice("Two-factor authentication is off.");
      await refresh();
    });

  return (
    <div className="w-full max-w-2xl p-6">
      <Card>
        <CardContent>
          <div className="flex flex-col gap-4">
            <div className="flex items-center gap-2">
              <ShieldCheck className="size-5" />
              <h2 className="text-xl font-semibold">Two-factor authentication</h2>
            </div>
            <p className="text-sm text-muted-foreground">
              Protect your dashboard login with a 6-digit code from an authenticator app (Google Authenticator,
              1Password, Authy, Microsoft Authenticator). Each code works only once.
            </p>

            {error && (
              <Alert variant="error">
                <CircleAlert />
                <AlertTitle>{error}</AlertTitle>
              </Alert>
            )}
            {notice && (
              <Alert variant="info">
                <ShieldCheck />
                <AlertTitle>{notice}</AlertTitle>
              </Alert>
            )}

            {status?.managed_by_env && (
              <Alert variant="info">
                <AlertTitle>Managed by the server</AlertTitle>
                <AlertDescription>
                  This admin login uses the UI_TOTP_SECRET set on the server. Change it there.
                </AlertDescription>
              </Alert>
            )}

            {status && !status.managed_by_env && (
              <p className="text-sm">
                Status: <strong>{status.enabled ? "On" : "Off"}</strong>
              </p>
            )}

            {status && !status.managed_by_env && !status.enabled && !setup && (
              <Button onClick={onStart} disabled={busy}>
                Set up two-factor authentication
              </Button>
            )}

            {setup && (
              <div className="flex flex-col gap-3">
                <p className="text-sm">
                  1. In your authenticator app, add an account and enter this setup key (time based):
                </p>
                <code className="break-all rounded-sm bg-muted p-2 text-sm select-all">{setup.secret}</code>
                <p className="text-sm">
                  Or open this link on a device with an authenticator app:{" "}
                  <a href={setup.otpauth_uri} className="underline break-all">
                    {setup.otpauth_uri}
                  </a>
                </p>
                <p className="text-sm">2. Enter the 6-digit code the app shows to finish:</p>
                <Input
                  value={code}
                  onChange={(e) => setCode(e.target.value)}
                  placeholder="123456"
                  inputMode="numeric"
                  autoComplete="one-time-code"
                  maxLength={8}
                />
                <Button onClick={onEnable} disabled={busy || code.trim().length < 6}>
                  Turn on
                </Button>
              </div>
            )}

            {status?.enabled && !status.managed_by_env && (
              <div className="flex flex-col gap-3">
                <p className="text-sm">To turn it off, enter a current code from your app:</p>
                <Input
                  value={code}
                  onChange={(e) => setCode(e.target.value)}
                  placeholder="123456"
                  inputMode="numeric"
                  autoComplete="one-time-code"
                  maxLength={8}
                />
                <Button variant="outline" onClick={onDisable} disabled={busy || code.trim().length < 6}>
                  Turn off
                </Button>
              </div>
            )}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
