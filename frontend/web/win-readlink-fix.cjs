// Windows filesystem compatibility shim:
// Some Windows virtual/exFAT drivers return EISDIR instead of EINVAL when
// fs.readlink() is called on a regular file. Normalize EISDIR -> EINVAL so
// Node/Next.js resolvers treat non-symlinks normally.
const fs = require("fs");

const origSync = fs.readlinkSync;
fs.readlinkSync = function patchedReadlinkSync(p, opts) {
  try {
    return origSync.call(this, p, opts);
  } catch (err) {
    if (err && err.code === "EISDIR") {
      err.code = "EINVAL";
    }
    throw err;
  }
};

const origCb = fs.readlink;
fs.readlink = function patchedReadlink(p, opts, cb) {
  if (typeof opts === "function") {
    cb = opts;
    opts = undefined;
  }
  return origCb.call(this, p, opts, (err, res) => {
    if (err && err.code === "EISDIR") {
      err.code = "EINVAL";
    }
    cb(err, res);
  });
};

if (fs.promises && fs.promises.readlink) {
  const origProm = fs.promises.readlink;
  fs.promises.readlink = async function patchedPromisesReadlink(p, opts) {
    try {
      return await origProm.call(this, p, opts);
    } catch (err) {
      if (err && err.code === "EISDIR") {
        err.code = "EINVAL";
      }
      throw err;
    }
  };
}
